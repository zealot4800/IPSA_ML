from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from config import Config, TaskConfig
from data import DatasetSource, open_dataset
from export import export_package, extract_qat_layers, package_path
from infer import Executor
from model import build_mlp, require_tensorflow
from preprocess import PreprocessingState, fit_preprocessor, iter_transformed
from prune import activation_variances, kept_neurons, neuron_scores, reconstruct_pruned_model
from cost import estimate_resources, execute_integer_layers, finalize_numerical_layers
from train import fit


@dataclass
class Candidate:
    identifier: str
    layers: list[dict[str, Any]]
    resources: dict[str, Any]
    validation_accuracy: float = 0.0


def _batch_factory(source: DatasetSource, state: PreprocessingState, split: str, batch_rows: int):
    return lambda: iter_transformed(source, state, split, batch_rows)


def _tf_dataset(source: DatasetSource, state: PreprocessingState, split: str, config: TaskConfig):
    tf = require_tensorflow()
    y_shape = (None,) if state.task_type == "multiclass_classification" else (None, 1)
    y_dtype = tf.int64 if state.task_type == "multiclass_classification" else tf.float32
    signature = (tf.TensorSpec((None, state.input_dim), tf.float32), tf.TensorSpec(y_shape, y_dtype))
    dataset = tf.data.Dataset.from_generator(
        _batch_factory(source, state, split, config.runtime.parquet_batch_rows), output_signature=signature
    )
    return dataset.unbatch().batch(config.training.batch_size).prefetch(1)


def _build_candidates(config: TaskConfig, source: DatasetSource, state: PreprocessingState) -> list[Candidate]:
    from qat import calibrate_hidden_scale_exponents, initialize_qat_model

    candidates: list[Candidate] = []
    train_data = _tf_dataset(source, state, "train", config)
    validation_data = _tf_dataset(source, state, "validation", config)
    train_batches = _batch_factory(source, state, "train", config.runtime.parquet_batch_rows)
    for architecture in config.training.architectures:
        baseline = build_mlp(
            state.input_dim, state.task_type, len(state.target_mapping), config.training, architecture
        )
        fit(
            baseline, train_data, validation_data, config.training.max_epochs,
            config.training.early_stopping_patience, config.runtime.verbosity,
        )
        variances = activation_variances(baseline, train_batches)
        scores = neuron_scores(baseline, variances, config.pruning.score_lambda)
        completed_widths: set[tuple[int, ...]] = set()
        for ratio in sorted(config.pruning.candidate_ratios):
            pruned, pruned_architecture = reconstruct_pruned_model(
                baseline, kept_neurons(scores, ratio), config.training, config.pruning,
                architecture, state.task_type
            )
            if pruned_architecture.hidden_widths in completed_widths:
                continue
            completed_widths.add(pruned_architecture.hidden_widths)
            fit(
                pruned, train_data, validation_data, config.pruning.max_epochs,
                config.pruning.early_stopping_patience, config.runtime.verbosity,
            )
            hidden_scales = calibrate_hidden_scale_exponents(
                pruned, train_batches, config.numerical.hidden_activation_bits
            )
            qat = initialize_qat_model(
                pruned, pruned_architecture, hidden_scales,
                tuple(state.input_scale_exponents), tuple(state.input_integer_bounds),
                config.numerical, config.qat,
            )
            fit(
                qat, train_data, validation_data, config.qat.max_epochs,
                config.qat.early_stopping_patience, config.runtime.verbosity,
            )
            raw_layers = extract_qat_layers(qat)
            layers = finalize_numerical_layers(
                raw_layers, state.input_scale_exponents, state.input_integer_bounds, config.numerical
            )
            resources = estimate_resources(layers, state.input_dim, config.numerical, config.target)
            ratio_id = f"{ratio:.2f}".replace(".", "p")
            candidates.append(Candidate(
                f"{architecture.id}__prune-{ratio_id}__{config.numerical.id}", layers, resources,
            ))
    return candidates


def _predictions(integer_logits: np.ndarray, task_type: str) -> np.ndarray:
    if task_type == "binary_classification":
        return (integer_logits.reshape(-1) >= 0).astype(np.int64)
    return integer_logits.argmax(axis=1)  # NumPy chooses the lowest index on ties.


def _evaluate_validation(candidates: list[Candidate], config: TaskConfig, source: DatasetSource, state: PreprocessingState) -> None:
    feasible_indices = [index for index, candidate in enumerate(candidates) if candidate.resources["feasible"]]
    if not feasible_indices:
        return
    correct = np.zeros(len(candidates), dtype=np.int64)
    total = 0
    for inputs, targets in iter_transformed(source, state, "validation", config.runtime.parquet_batch_rows):
        truth = targets.astype(np.int64).reshape(-1)
        total += truth.size
        for index in feasible_indices:
            logits, _ = execute_integer_layers(inputs, candidates[index].layers, state.input_scale_exponents)
            correct[index] += int(np.sum(_predictions(logits, state.task_type) == truth))
    if total == 0:
        raise ValueError("Validation partition is empty")
    for index in feasible_indices:
        candidates[index].validation_accuracy = float(correct[index] / total)


def _select_candidate(candidates: list[Candidate], config: TaskConfig) -> Candidate:
    feasible = [candidate for candidate in candidates if candidate.resources["feasible"]]
    if not feasible:
        failures = sorted({reason for candidate in candidates for reason in candidate.resources["constraint_failures"]})
        raise RuntimeError(f"No candidate meets the declared profile; blocking constraint(s): {', '.join(failures)}")
    best_accuracy = max(candidate.validation_accuracy for candidate in feasible)
    eligible = [
        candidate for candidate in feasible
        if candidate.validation_accuracy >= best_accuracy - config.selection.accuracy_tolerance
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
        predictions = _predictions(exported_logits, state.task_type)
        truth = targets.astype(np.int64).reshape(-1)
        correct += int(np.sum(predictions == truth))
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
    if not candidates:
        raise RuntimeError(f"No structurally distinct candidates were produced for {config.dataset.task}")
    _evaluate_validation(candidates, config, source, state)
    selected = _select_candidate(candidates, config)
    final_output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{final_output.stem}-selected-", dir=final_output.parent) as temporary:
        staged = Path(temporary) / final_output.name
        export_package(
            config, state, selected.layers, selected.resources, selected.identifier, staged
        )
        held_out_accuracy = _evaluate_frozen_selection(
            selected, Executor(staged), config, source, state
        )
        staged.replace(final_output)
    print(
        f"{config.dataset.task}: accuracy={held_out_accuracy:.4f}, "
        f"estimated_normalized_cost={selected.resources['normalized_cost']:.4f}, output={final_output}"
    )
    return final_output


def run_search(config: Config) -> list[Path]:
    existing = [package_path(task) for task in config.tasks if package_path(task).exists()]
    if existing:
        raise FileExistsError(f"Selected package path already exists; preserve or move it before running: {existing[0]}")
    require_tensorflow()
    return [run_task(task) for task in config.tasks]
