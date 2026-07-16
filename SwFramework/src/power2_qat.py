from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from config import AppConfig
from dataset_loader import load_dataset_pickle
from metrics import accuracy_score, print_classification_summary
from model import build_mlp
from model_manifest import default_manifest_path, default_model_name, default_model_path
from preprocessing import prepare_features_and_labels


def require_tensorflow():
    try:
        import tensorflow as tf
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "TensorFlow is required for power-of-two QAT. Install dependencies with "
            "`python3 -m pip install -r SwFramework/requirements.txt`."
        ) from exc
    return tf


tf = require_tensorflow()


@tf.keras.utils.register_keras_serializable(package="DataPlaneML")
class PowerOfTwoDense(tf.keras.layers.Layer):
    def __init__(
        self,
        units: int,
        activation: str = "linear",
        min_shift: int = -8,
        max_shift: int = 2,
        zero_threshold: float = 2 ** -8,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.units = int(units)
        self.activation_name = activation
        self.activation = tf.keras.activations.get(activation)
        self.min_shift = int(min_shift)
        self.max_shift = int(max_shift)
        self.zero_threshold = float(zero_threshold)

    def build(self, input_shape: Any) -> None:
        input_dim = int(input_shape[-1])
        self.kernel = self.add_weight(
            name="kernel",
            shape=(input_dim, self.units),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.bias = self.add_weight(
            name="bias",
            shape=(self.units,),
            initializer="zeros",
            trainable=True,
        )

    def call(self, inputs: Any) -> Any:
        quant_kernel = power2_quantize_ste(
            self.kernel,
            min_shift=self.min_shift,
            max_shift=self.max_shift,
            zero_threshold=self.zero_threshold,
        )
        output = tf.linalg.matmul(inputs, quant_kernel) + self.bias
        return self.activation(output)

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update(
            {
                "units": self.units,
                "activation": self.activation_name,
                "min_shift": self.min_shift,
                "max_shift": self.max_shift,
                "zero_threshold": self.zero_threshold,
            }
        )
        return config

    def quantized_weights(self) -> tuple[np.ndarray, np.ndarray]:
        kernel = power2_quantize_numpy(
            self.kernel.numpy(),
            min_shift=self.min_shift,
            max_shift=self.max_shift,
            zero_threshold=self.zero_threshold,
        )
        return kernel, self.bias.numpy()


def power2_quantize_ste(weights: Any, min_shift: int, max_shift: int, zero_threshold: float) -> Any:
    abs_weights = tf.abs(weights)
    safe_abs = tf.maximum(abs_weights, zero_threshold)
    log2 = tf.math.log(safe_abs) / tf.math.log(tf.constant(2.0, dtype=weights.dtype))
    shifts = tf.clip_by_value(tf.round(log2), min_shift, max_shift)
    quantized = tf.sign(weights) * tf.pow(tf.constant(2.0, dtype=weights.dtype), shifts)
    quantized = tf.where(abs_weights < zero_threshold, tf.zeros_like(quantized), quantized)
    return weights + tf.stop_gradient(quantized - weights)


def power2_quantize_numpy(weights: np.ndarray, min_shift: int, max_shift: int, zero_threshold: float) -> np.ndarray:
    quantized = np.zeros_like(weights, dtype=np.float32)
    mask = np.abs(weights) >= zero_threshold
    shifts = np.round(np.log2(np.maximum(np.abs(weights[mask]), zero_threshold)))
    shifts = np.clip(shifts, min_shift, max_shift)
    quantized[mask] = np.sign(weights[mask]) * np.power(2.0, shifts)
    return quantized


def build_power2_qat_model(input_dim: int, num_classes: int, config: AppConfig):
    tf.random.set_seed(config.training.random_seed)
    layers: list[Any] = [tf.keras.layers.Input(shape=(input_dim,))]
    for layer_config in config.training.hidden_layers:
        layers.append(
            PowerOfTwoDense(
                layer_config.units,
                activation=layer_config.activation,
                min_shift=config.quantization.min_shift,
                max_shift=config.quantization.max_shift,
                zero_threshold=config.quantization.zero_threshold,
            )
        )
    layers.append(
        PowerOfTwoDense(
            num_classes,
            activation="softmax",
            min_shift=config.quantization.min_shift,
            max_shift=config.quantization.max_shift,
            zero_threshold=config.quantization.zero_threshold,
        )
    )
    model = tf.keras.Sequential(layers)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.quantization.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def copy_dense_weights(source_model: Any, qat_model: Any) -> None:
    source_dense = [layer for layer in source_model.layers if len(layer.get_weights()) == 2]
    target_dense = [layer for layer in qat_model.layers if isinstance(layer, PowerOfTwoDense)]
    if len(source_dense) != len(target_dense):
        raise ValueError(f"Dense layer count mismatch: source={len(source_dense)} target={len(target_dense)}")
    for source_layer, target_layer in zip(source_dense, target_dense):
        target_layer.set_weights(source_layer.get_weights())


def source_model_path(config: AppConfig) -> Path:
    if not config.quantization.source_model_suffix:
        return default_model_path(config)
    source_dataset = replace(config.dataset, model_suffix=config.quantization.source_model_suffix)
    return default_model_path(replace(config, dataset=source_dataset))


def warmup_float_model(config: AppConfig, x_train: np.ndarray, y_train: np.ndarray, input_dim: int, num_classes: int) -> Any:
    warmup_model = build_mlp(input_dim, num_classes, config.training)
    if config.quantization.float_warmup_epochs <= 0:
        print("Float warmup disabled; using initialized float weights before QAT.")
        return warmup_model

    print(f"Running float warmup for {config.quantization.float_warmup_epochs} epochs.")
    warmup_model.fit(
        x_train,
        y_train,
        epochs=config.quantization.float_warmup_epochs,
        batch_size=config.training.batch_size,
        validation_split=config.training.validation_split,
        verbose=2,
    )
    return warmup_model


def train_power2_qat(config: AppConfig) -> None:
    train_df, test_df, path = load_dataset_pickle(config.paths.dataset_root, config.dataset)
    x_train, x_test, y_train, y_test, feature_cols, class_names = prepare_features_and_labels(
        train_df,
        test_df,
        config.dataset,
    )
    print(f"Reading: {path}")
    print("\nPower-of-two QAT setup")
    print(f"  train samples: {x_train.shape[0]}")
    print(f"  test samples: {x_test.shape[0]}")
    print(f"  features: {x_train.shape[1]} -> {feature_cols}")
    print(f"  classes: {len(class_names)} -> {class_names}")
    print(f"  hidden layers: {[layer.units for layer in config.training.hidden_layers]}")
    print(f"  float warmup epochs: {config.quantization.float_warmup_epochs}")
    print(f"  fine-tune epochs: {config.quantization.fine_tune_epochs}")
    print(f"  shifts: [{config.quantization.min_shift}, {config.quantization.max_shift}]")
    print(f"  zero threshold: {config.quantization.zero_threshold}")

    model = build_power2_qat_model(x_train.shape[1], len(class_names), config)

    loaded_source = False
    candidate_source = source_model_path(config)
    if candidate_source.exists():
        print(f"Loading float source model: {candidate_source}")
        source = tf.keras.models.load_model(candidate_source)
        try:
            copy_dense_weights(source, model)
            loaded_source = True
        except ValueError as exc:
            print(f"Float source model is not shape-compatible: {exc}")
    else:
        print(f"Float source model not found: {candidate_source}")

    if not loaded_source:
        source = warmup_float_model(config, x_train, y_train, x_train.shape[1], len(class_names))
        copy_dense_weights(source, model)

    model.fit(
        x_train,
        y_train,
        epochs=config.quantization.fine_tune_epochs,
        batch_size=config.training.batch_size,
        validation_split=config.training.validation_split,
        verbose=2,
    )

    y_pred = model.predict(x_test, verbose=0).argmax(axis=1)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nPower-of-two QAT test accuracy: {accuracy:.4f}")
    print_classification_summary(y_test, y_pred, class_names)

    config.paths.model_dir.mkdir(parents=True, exist_ok=True)
    model_path = default_model_path(config)
    model.save(model_path)
    print(f"Saved QAT model: {model_path}")
    manifest_path = export_power2_manifest(
        config=config,
        model=model,
        model_path=model_path,
        feature_columns=feature_cols,
        class_names=class_names,
    )
    print(f"Saved power-of-two manifest: {manifest_path}")


def export_power2_manifest(
    config: AppConfig,
    model: Any,
    model_path: Path,
    feature_columns: list[str],
    class_names: list[str],
) -> Path:
    layers = []
    dense_index = 0
    for layer in model.layers:
        if not isinstance(layer, PowerOfTwoDense):
            continue
        kernel, biases = layer.quantized_weights()
        layers.append(
            {
                "index": dense_index,
                "type": "PowerOfTwoDense",
                "name": layer.name,
                "input_neurons": int(kernel.shape[0]),
                "output_neurons": int(kernel.shape[1]),
                "activation": layer.activation_name,
                "weights": kernel.tolist(),
                "biases": biases.tolist(),
                "quantization": {
                    "type": "power_of_two",
                    "min_shift": config.quantization.min_shift,
                    "max_shift": config.quantization.max_shift,
                    "zero_threshold": config.quantization.zero_threshold,
                },
            }
        )
        dense_index += 1

    manifest = {
        "model_name": default_model_name(config),
        "source_model": str(model_path),
        "dataset": {
            "name": config.dataset.name,
            "packet_view": config.dataset.packet_view,
            "target_column": config.dataset.target_column,
            "drop_columns": list(config.dataset.drop_columns),
            "feature_columns": feature_columns,
            "normalize": config.dataset.normalize,
            "class_names": class_names,
        },
        "quantization": {
            "type": "power_of_two_qat",
            "min_shift": config.quantization.min_shift,
            "max_shift": config.quantization.max_shift,
            "zero_threshold": config.quantization.zero_threshold,
        },
        "layers": layers,
    }

    manifest_path = default_manifest_path(config)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    import json

    with manifest_path.open("w", encoding="utf-8") as manifest_file:
        json.dump(manifest, manifest_file, indent=2)
        manifest_file.write("\n")
    return manifest_path
