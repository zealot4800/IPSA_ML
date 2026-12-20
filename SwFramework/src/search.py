from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from math import ceil
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from config import Config, TaskConfig
from cost import estimate_resources, execute_integer_layers, finalize_numerical_layers
from data import DatasetSource, open_dataset
from export import extract_qat_layers, package_path, staged_package
from infer import Executor, class_indices
from model import build_mlp, fit
from preprocess import PreprocessingState, fit_preprocessor, iter_transformed
from prune import activation_variances, kept_neurons, neuron_scores, reconstruct_pruned_model
from qat import calibrate_hidden_scale_exponents, initialize_qat_model


@dataclass
class Candidate:
    identifier: str
    layers: list[dict[str, Any]]
    resources: dict[str, Any]
    validation_accuracy: float = 0.0


def _tf_dataset(source: DatasetSource, state: PreprocessingState, split: str, config: TaskConfig):
    y_shape = (None,) if state.task_type == "multiclass_classification" else (None, 1)
    y_dtype = tf.int64 if state.task_type == "multiclass_classification" else tf.float32
    signature = (tf.TensorSpec((None, state.input_dim), tf.float32), tf.TensorSpec(y_shape, y_dtype))
    dataset = tf.data.Dataset.from_generator(
        partial(iter_transformed, source, state, split, config.runtime.parquet_batch_rows), output_signature=signature
    )
    batch_size = config.training.batch_size
    batch_count = ceil(source.row_counts[split] / batch_size)
    dataset = dataset.unbatch().batch(batch_size)
    return dataset.apply(tf.data.experimental.assert_cardinality(batch_count)).prefetch(1)


def _build_candidates(config: TaskConfig, source: DatasetSource, state: PreprocessingState) -> list[Candidate]:
    candidates: list[Candidate] = []
    train_data = _tf_dataset(source, state, "train", config)
    validation_data = _tf_dataset(source, state, "validation", config)
    train_batches = partial(iter_transformed, source, state, "train", config.runtime.parquet_batch_rows)
    verbosity = config.runtime.verbosity
    for architecture in config.training.architectures:
        baseline = build_mlp(
            state.input_dim, state.task_type, len(state.target_mapping), config.training, architecture.hidden_widths
        )
        fit(baseline, train_data, validation_data, config.training, verbosity)
        variances = activation_variances(baseline, train_batches)
        scores = neuron_scores(baseline, variances, config.pruning.score_lambda)
        completed_widths: set[tuple[int, ...]] = set()
        for ratio in sorted(config.pruning.candidate_ratios):
            kept = kept_neurons(scores, ratio)
            widths = tuple(map(len, kept))
            if widths in completed_widths:
                continue
            completed_widths.add(widths)
            pruned = reconstruct_pruned_model(baseline, kept, config.training, config.pruning, state.task_type)
            fit(pruned, train_data, validation_data, config.pruning, verbosity)
            hidden_scales = calibrate_hidden_scale_exponents(
                pruned, train_batches, config.numerical.hidden_activation_bits
            )
            qat = initialize_qat_model(
                pruned, hidden_scales,
                tuple(state.input_scale_exponents), tuple(state.input_integer_bounds),
                config.numerical, config.qat,
            )
            fit(qat, train_data, validation_data, config.qat, verbosity)
            layers = finalize_numerical_layers(
                extract_qat_layers(qat), state.input_scale_exponents, state.input_integer_bounds, config.numerical
            )
            resources = estimate_resources(layers, state.input_dim, config.numerical, config.target)
            ratio_id = f"{ratio:.2f}".replace(".", "p")
            candidates.append(Candidate(
                f"{architecture.id}__prune-{ratio_id}__{config.numerical.id}", layers, resources,
            ))
    return candidates


def _evaluate_validation(
    candidates: list[Candidate], config: TaskConfig, source: DatasetSource, state: PreprocessingState,
) -> None:
    correct = np.zeros(len(candidates), dtype=np.int64)
    total = 0
    for inputs, targets in iter_transformed(source, state, "validation", config.runtime.parquet_batch_rows):
        truth = targets.reshape(-1)
        total += truth.size
        for index, candidate in enumerate(candidates):
            logits, _ = execute_integer_layers(inputs, candidate.layers, state.input_scale_exponents)
            correct[index] += np.count_nonzero(class_indices(logits, state.task_type) == truth)
    if total == 0:
        raise ValueError("Validation partition is empty")
    for candidate, count in zip(candidates, correct):
        candidate.validation_accuracy = float(count / total)


def _select_candidate(candidates: list[Candidate], config: TaskConfig) -> Candidate:
    best_accuracy = max(candidate.validation_accuracy for candidate in candidates)
    eligible = [
        candidate for candidate in candidates
        if candidate.validation_accuracy >= best_accuracy - config.selection.accuracy_tolerance_pp / 100
    ]
    return min(
        eligible,
        key=lambda candidate: (
            candidate.resources["normalized_cost"], -candidate.validation_accuracy,
            candidate.resources["modeled_latency_cycles"], candidate.resources["parameter_bytes"],
            candidate.identifier,
        ),
    )


def _evaluate_frozen_selection(
    selected: Candidate, executor: Executor, config: TaskConfig,
    source: DatasetSource, state: PreprocessingState,
) -> float:
    correct = 0
    total = 0
    maximum_difference = 0
    for inputs, targets in iter_transformed(source, state, "test", config.runtime.parquet_batch_rows):
        direct_logits, direct_exponent = execute_integer_layers(inputs, selected.layers, state.input_scale_exponents)
        exported_logits, exported_exponent = executor.execute(inputs)
        if direct_exponent != exported_exponent:
            raise RuntimeError("Exported final-logit scale differs from the selected numerical model")
        maximum_difference = max(maximum_difference, int(np.max(np.abs(direct_logits - exported_logits), initial=0)))
        predictions = executor.classes(exported_logits)
        truth = targets.reshape(-1)
        correct += np.count_nonzero(predictions == truth)
        total += truth.size
    if total == 0:
        raise ValueError("Held-out test partition is empty")
    if maximum_difference > config.selection.executor_agreement_tolerance:
        raise RuntimeError(
            f"Exported execution differs from the frozen numerical model by {maximum_difference} integer units"
        )
    return correct / total


def run_task(config: TaskConfig) -> Path:
    final_output = package_path(config)
    source = open_dataset(config.paths, config.dataset)
    state = fit_preprocessor(source, config.runtime.parquet_batch_rows)
    candidates = _build_candidates(config, source, state)
    feasible = [candidate for candidate in candidates if candidate.resources["feasible"]]
    if not feasible:
        failures = sorted({reason for candidate in candidates for reason in candidate.resources["constraint_failures"]})
        raise RuntimeError(f"No candidate meets the declared profile; blocking constraint(s): {', '.join(failures)}")
    _evaluate_validation(feasible, config, source, state)
    selected = _select_candidate(feasible, config)
    with staged_package(config, state, selected.layers, selected.resources, selected.identifier) as staged:
        held_out_accuracy = _evaluate_frozen_selection(selected, Executor(staged), config, source, state)
    print(
        f"{config.dataset.task}: accuracy={held_out_accuracy:.4f}, "
        f"estimated_normalized_cost={selected.resources['normalized_cost']:.4f}, output={final_output}"
    )
    return final_output


def run_search(config: Config) -> list[Path]:
    for task in config.tasks:
        path = package_path(task)
        if path.exists():
            raise FileExistsError(f"Selected model package already exists: {path}")
    return [run_task(task) for task in config.tasks]
