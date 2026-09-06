from __future__ import annotations

from typing import Any, Callable, Iterator

import numpy as np

from config import Architecture, Pruning, Training
from model import build_mlp, dense_layers, require_tensorflow


BatchFactory = Callable[[], Iterator[tuple[np.ndarray, np.ndarray]]]


def activation_variances(model: Any, train_batches: BatchFactory) -> list[np.ndarray]:
    tf = require_tensorflow()
    hidden = dense_layers(model)[:-1]
    observer = tf.keras.Model(model.input, [layer.output for layer in hidden])
    counts = [0] * len(hidden)
    sums = [np.zeros(layer.units, dtype=np.float64) for layer in hidden]
    squares = [np.zeros(layer.units, dtype=np.float64) for layer in hidden]
    for inputs, _ in train_batches():
        outputs = observer(inputs, training=False)
        if len(hidden) == 1:
            outputs = [outputs]
        for index, values in enumerate(outputs):
            array = np.asarray(values, dtype=np.float64)
            counts[index] += array.shape[0]
            sums[index] += array.sum(axis=0)
            squares[index] += np.square(array).sum(axis=0)
    if any(count == 0 for count in counts):
        raise ValueError("Cannot compute pruning statistics from an empty training partition")
    return [np.maximum(squares[i] / counts[i] - np.square(sums[i] / counts[i]), 0.0) for i in range(len(hidden))]


def neuron_scores(model: Any, variances: list[np.ndarray], score_lambda: float) -> list[np.ndarray]:
    return [
        score_lambda * np.sum(np.square(layer.get_weights()[0]), axis=0) + (1 - score_lambda) * variance
        for layer, variance in zip(dense_layers(model)[:-1], variances)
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
    architecture: Architecture, task_type: str,
) -> tuple[Any, Architecture]:
    source = dense_layers(baseline)
    if len(source) != len(kept) + 1:
        raise ValueError("Pruning indices do not match baseline hidden layers")
    pruned_architecture = Architecture(architecture.id, tuple(len(indices) for indices in kept))
    model = build_mlp(
        int(source[0].get_weights()[0].shape[0]), task_type,
        int(baseline.output_shape[-1]), training, pruned_architecture, pruning.learning_rate,
    )
    target = dense_layers(model)
    previous: np.ndarray | None = None
    for index, current in enumerate(kept):
        kernel, bias = source[index].get_weights()
        if previous is not None:
            kernel = kernel[previous, :]
        target[index].set_weights([kernel[:, current], bias[current]])
        previous = current
    output_kernel, output_bias = source[-1].get_weights()
    target[-1].set_weights([output_kernel[previous, :], output_bias])
    return model, pruned_architecture
