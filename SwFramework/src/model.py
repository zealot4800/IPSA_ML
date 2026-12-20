from __future__ import annotations

from typing import Callable, Iterator

import numpy as np
import tensorflow as tf

from config import FitSettings, Training


BatchFactory = Callable[[], Iterator[tuple[np.ndarray, np.ndarray]]]


def build_mlp(
    input_dim: int,
    task_type: str,
    class_count: int,
    training: Training,
    hidden_widths: tuple[int, ...],
    learning_rate: float | None = None,
) -> tf.keras.Model:
    tf.keras.utils.set_random_seed(training.random_seed)
    layers = [tf.keras.layers.Input(shape=(input_dim,), name="features")]
    for index, width in enumerate(hidden_widths):
        layers.append(tf.keras.layers.Dense(width, activation=training.activation, name=f"hidden_{index}"))
    if task_type == "binary_classification":
        units, activation, loss = 1, "sigmoid", "binary_crossentropy"
    elif task_type == "multiclass_classification" and class_count >= 3:
        units, activation, loss = class_count, "softmax", "sparse_categorical_crossentropy"
    else:
        raise ValueError(f"Unsupported classification task: {task_type!r} with {class_count} classes")
    layers.append(tf.keras.layers.Dense(units, activation=activation, name="output"))
    model = tf.keras.Sequential(layers, name="mlp")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate or training.learning_rate),
        loss=loss,
        metrics=["accuracy"],
    )
    return model


def fit(model: tf.keras.Model, train_data: tf.data.Dataset, validation_data: tf.data.Dataset,
        settings: FitSettings, verbosity: int) -> None:
    stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=settings.early_stopping_patience, restore_best_weights=True
    )
    model.fit(
        train_data, validation_data=validation_data, epochs=settings.max_epochs,
        callbacks=[stopping], verbose=verbosity,
    )


def hidden_activations(model: tf.keras.Model, train_batches: BatchFactory) -> Iterator[list[tf.Tensor]]:
    """Stream the same hidden layers for pruning statistics and QAT calibration."""
    observer = tf.keras.Model(model.inputs[0], [layer.output for layer in model.layers[:-1]])
    for inputs, _ in train_batches():
        yield tf.nest.flatten(observer(inputs, training=False))
