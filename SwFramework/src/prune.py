from __future__ import annotations

from typing import Any

import numpy as np

from config import Pruning, Training
from model import BatchFactory, build_mlp, hidden_activations


def activation_variances(model: Any, train_batches: BatchFactory) -> list[np.ndarray]:
    count = 0
    sums = [np.zeros(layer.units, dtype=np.float64) for layer in model.layers[:-1]]
    squares = [np.zeros_like(total) for total in sums]
    for outputs in hidden_activations(model, train_batches):
        count += outputs[0].shape[0]
        for index, values in enumerate(outputs):
            array = np.asarray(values, dtype=np.float64)
            sums[index] += array.sum(axis=0)
            squares[index] += np.square(array).sum(axis=0)
    if not count:
        raise ValueError("Cannot compute pruning statistics from an empty training partition")
    return [np.maximum(sq / count - np.square(total / count), 0.0) for total, sq in zip(sums, squares)]


def neuron_scores(model: Any, variances: list[np.ndarray], score_lambda: float) -> list[np.ndarray]:
    return [
        score_lambda * np.sum(np.square(layer.get_weights()[0]), axis=0) + (1 - score_lambda) * variance
        for layer, variance in zip(model.layers[:-1], variances)
    ]


def kept_neurons(scores: list[np.ndarray], ratio: float) -> list[np.ndarray]:
    kept = []
    for values in scores:
        remove_count = min(values.size - 1, max(1, int(np.floor(ratio * values.size))))
        keep_count = values.size - remove_count
        ranked = np.lexsort((np.arange(values.size), -values))
        kept.append(np.sort(ranked[:keep_count]))
    return kept


def reconstruct_pruned_model(
    baseline: Any, kept: list[np.ndarray], training: Training, pruning: Pruning,
    task_type: str,
) -> Any:
    if len(baseline.layers) != len(kept) + 1:
        raise ValueError("Pruning indices do not match baseline hidden layers")
    model = build_mlp(
        baseline.input_shape[-1], task_type, baseline.output_shape[-1],
        training, tuple(map(len, kept)), pruning.learning_rate,
    )
    # Keep every input feature and output class, slicing only the hidden neurons.
    previous = slice(None)
    for source, target, current in zip(baseline.layers, model.layers, [*kept, slice(None)], strict=True):
        kernel, bias = source.get_weights()
        target.set_weights([kernel[previous, :][:, current], bias[current]])
        previous = current
    return model
