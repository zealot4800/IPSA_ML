from __future__ import annotations

from typing import Any

from config import Architecture, Training


def require_tensorflow():
    try:
        import tensorflow as tf
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("TensorFlow is required; install SwFramework/requirements.txt") from exc
    return tf


def output_spec(task_type: str, class_count: int) -> tuple[int, str, str]:
    if task_type == "binary_classification":
        return 1, "sigmoid", "binary_crossentropy"
    if task_type == "multiclass_classification":
        if class_count < 3:
            raise ValueError("Multiclass classification requires at least three classes")
        return class_count, "softmax", "sparse_categorical_crossentropy"
    raise ValueError(f"Unsupported classification task: {task_type!r}")


def build_mlp(
    input_dim: int,
    task_type: str,
    class_count: int,
    training: Training,
    architecture: Architecture,
    learning_rate: float | None = None,
):
    tf = require_tensorflow()
    tf.keras.utils.set_random_seed(training.random_seed)
    layers: list[Any] = [tf.keras.layers.Input(shape=(input_dim,), name="features")]
    for index, width in enumerate(architecture.hidden_widths):
        layers.append(tf.keras.layers.Dense(width, activation=training.activation, name=f"hidden_{index}"))
        if training.dropout:
            layers.append(tf.keras.layers.Dropout(training.dropout, name=f"dropout_{index}"))
    units, activation, loss = output_spec(task_type, class_count)
    layers.append(tf.keras.layers.Dense(units, activation=activation, name="output"))
    model = tf.keras.Sequential(layers, name="mlp")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate or training.learning_rate),
        loss=loss,
        metrics=["accuracy"],
    )
    return model


def dense_layers(model: Any) -> list[Any]:
    return [layer for layer in model.layers if len(layer.get_weights()) == 2]
