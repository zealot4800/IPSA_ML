from __future__ import annotations

import json
import tempfile
from zipfile import ZipFile
from pathlib import Path
from typing import Any

from config import AppConfig


def default_model_name(config: AppConfig) -> str:
    suffix = f"_{config.dataset.model_suffix}" if config.dataset.model_suffix else ""
    return f"{config.dataset.name}_p{config.dataset.packet_view}_mlp{suffix}"


def default_model_path(config: AppConfig) -> Path:
    return config.paths.model_dir / f"{default_model_name(config)}.keras"


def default_manifest_path(config: AppConfig) -> Path:
    return config.paths.manifest_dir / f"{default_model_name(config)}_manifest.json"


def export_keras_model_manifest(
    config: AppConfig,
    model: Any | None = None,
    model_path: Path | None = None,
    manifest_path: Path | None = None,
    feature_columns: list[str] | None = None,
    class_names: list[str] | None = None,
) -> Path:
    if model_path is None:
        model_path = default_model_path(config)
    if manifest_path is None:
        manifest_path = default_manifest_path(config)

    if model is None:
        try:
            model = load_keras_model(model_path)
        except ModuleNotFoundError as exc:
            print(f"TensorFlow model load failed ({exc}). Falling back to direct .keras archive export.")
            return export_keras_archive_manifest(config, model_path, manifest_path)

    layers = []
    dense_index = 0
    for layer in model.layers:
        weights = layer.get_weights()
        if len(weights) != 2:
            continue

        weight_matrix, bias_vector = weights
        if weight_matrix.ndim != 2 or bias_vector.ndim != 1:
            continue

        layers.append(
            {
                "index": dense_index,
                "type": "Dense",
                "name": layer.name,
                "input_neurons": int(weight_matrix.shape[0]),
                "output_neurons": int(weight_matrix.shape[1]),
                "activation": activation_name(layer),
                "weights": weight_matrix.tolist(),
                "biases": bias_vector.tolist(),
            }
        )
        dense_index += 1

    if not layers:
        raise ValueError(f"No Dense layers with weights found in model: {model_path}")

    manifest = {
        "model_name": default_model_name(config),
        "source_model": str(model_path),
        "dataset": {
            "name": config.dataset.name,
            "packet_view": config.dataset.packet_view,
            "target_column": config.dataset.target_column,
            "drop_columns": list(config.dataset.drop_columns),
            "feature_columns": feature_columns or list(config.dataset.feature_columns),
            "normalize": config.dataset.normalize,
            "class_names": class_names or [],
        },
        "layers": layers,
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as manifest_file:
        json.dump(manifest, manifest_file, indent=2)
        manifest_file.write("\n")

    print(f"Saved model manifest: {manifest_path}")
    return manifest_path


def load_keras_model(model_path: Path):
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found: {model_path}")

    try:
        import tensorflow as tf
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "TensorFlow is required to load a .keras model and export a manifest. "
            "Install dependencies with `python3 -m pip install -r SwFramework/requirements.txt`."
        ) from exc

    return tf.keras.models.load_model(model_path)


def activation_name(layer: Any) -> str:
    activation = getattr(layer, "activation", None)
    name = getattr(activation, "__name__", None)
    if name:
        return str(name).lower()
    return "none"


def export_keras_archive_manifest(config: AppConfig, model_path: Path, manifest_path: Path) -> Path:
    try:
        import h5py
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "h5py is required for fallback .keras manifest export. Install dependencies with "
            "`python3 -m pip install -r SwFramework/requirements.txt`."
        ) from exc

    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found: {model_path}")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        with ZipFile(model_path) as archive:
            config_json = json.loads(archive.read("config.json"))
            archive.extract("model.weights.h5", tmpdir_path)

        dense_configs = collect_dense_layer_configs(config_json)
        weights_path = tmpdir_path / "model.weights.h5"
        with h5py.File(weights_path, "r") as weights_file:
            layers = [
                dense_manifest_from_h5(weights_file, dense_config, dense_index)
                for dense_index, dense_config in enumerate(dense_configs)
            ]

    manifest = {
        "model_name": default_model_name(config),
        "source_model": str(model_path),
        "dataset": {
            "name": config.dataset.name,
            "packet_view": config.dataset.packet_view,
            "target_column": config.dataset.target_column,
            "drop_columns": list(config.dataset.drop_columns),
            "feature_columns": list(config.dataset.feature_columns),
            "normalize": config.dataset.normalize,
            "class_names": [],
        },
        "layers": layers,
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as manifest_file:
        json.dump(manifest, manifest_file, indent=2)
        manifest_file.write("\n")

    print(f"Saved model manifest: {manifest_path}")
    return manifest_path


def collect_dense_layer_configs(config_json: dict[str, Any]) -> list[dict[str, Any]]:
    model_config = config_json.get("config", {})
    dense_layers = []
    for layer in model_config.get("layers", []):
        if layer.get("class_name") != "Dense":
            continue
        layer_config = layer.get("config", {})
        build_config = layer.get("build_config", {})
        input_shape = build_config.get("input_shape", [])
        if len(input_shape) < 2:
            raise ValueError(f"Dense layer {layer_config.get('name')} is missing input_shape")
        dense_layers.append(
            {
                "name": layer_config["name"],
                "input_neurons": int(input_shape[-1]),
                "output_neurons": int(layer_config["units"]),
                "activation": str(layer_config.get("activation", "none")).lower(),
            }
        )
    if not dense_layers:
        raise ValueError("No Dense layers found in .keras config.json")
    return dense_layers


def dense_manifest_from_h5(weights_file: Any, dense_config: dict[str, Any], dense_index: int) -> dict[str, Any]:
    layer_name = dense_config["name"]
    layer_group = find_h5_group_for_layer(weights_file, layer_name)
    kernel = layer_group["vars"]["0"][()]
    biases = layer_group["vars"]["1"][()]

    return {
        "index": dense_index,
        "type": "Dense",
        "name": layer_name,
        "input_neurons": dense_config["input_neurons"],
        "output_neurons": dense_config["output_neurons"],
        "activation": dense_config["activation"],
        "weights": kernel.tolist(),
        "biases": biases.tolist(),
    }


def find_h5_group_for_layer(weights_file: Any, layer_name: str) -> Any:
    if "layers" in weights_file and layer_name in weights_file["layers"]:
        return weights_file["layers"][layer_name]

    matches = []

    def visitor(name: str, obj: Any) -> None:
        if name.endswith(f"/{layer_name}") and "vars" in obj:
            matches.append(obj)

    weights_file.visititems(visitor)
    if not matches:
        raise KeyError(f"Could not find weights for Dense layer {layer_name!r} in model.weights.h5")
    return matches[0]
