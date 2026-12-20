from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any, Iterator

import numpy as np
import yaml

from config import TaskConfig, serialized_config
from preprocess import PreprocessingState


def load_catalogue(path: Path) -> dict[str, Any]:
    catalogue = json.loads(path.read_text(encoding="utf-8"))
    for primitive in catalogue["primitives"]:
        name = primitive.get("reference_implementation")
        if name not in {"neuron_block", "relu", "identity", "sigmoid", "softmax"}:
            raise ValueError(f"Unknown primitive reference implementation: {name!r}")
    return catalogue


def package_path(config: TaskConfig) -> Path:
    return config.paths.output_root / config.dataset.id / config.run_id


def extract_qat_layers(model: Any) -> list[dict[str, Any]]:
    layers = []
    for layer in model.layers:
        class_name = layer.__class__.__name__
        if class_name in {"InputLayer", "InputQuantizer"}:
            continue
        if class_name != "IntegerAwareDense" or not hasattr(layer, "quantized_weights"):
            raise ValueError(f"Unsupported inference operation {class_name!r}")
        weights, bias = layer.quantized_weights()
        layers.append({
            "weights": weights, "bias": bias, "activation": layer.activation_name,
            "output_scale_exponent": layer.output_scale_exponent,
            "qat_accumulator_scale_exponent": layer.accumulator_scale_exponent,
            "qat_accumulator_bits": layer.accumulator_bits,
        })
    if not layers:
        raise ValueError("No integer-aware QAT layers found")
    return layers


@contextmanager
def staged_package(
    config: TaskConfig,
    state: PreprocessingState,
    layers: list[dict[str, Any]],
    resources: dict[str, Any],
    candidate_id: str,
) -> Iterator[Path]:
    """Publish the package only after the caller verifies its staged contents."""
    destination = package_path(config)
    if destination.exists():
        raise FileExistsError(f"Selected model package already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    settings = serialized_config(config)
    catalogue = load_catalogue(config.paths.primitive_catalogue)
    versions = {item["identifier"]: item["version"] for item in catalogue["primitives"]}
    with tempfile.TemporaryDirectory(prefix=f".{config.dataset.id}-", dir=destination.parent) as temporary:
        root = Path(temporary)
        state.save(root / "preprocess.json")
        shutil.copy2(config.paths.primitive_catalogue, root / "primitives.json")
        arrays: dict[str, np.ndarray] = {}
        nodes: list[dict[str, Any]] = []
        connections: list[dict[str, Any]] = []
        previous, previous_dim = "input", state.input_dim
        for index, layer in enumerate(layers):
            codes = np.asarray(layer["weight_codes"], dtype=np.uint8)
            biases = np.asarray(layer["bias_integers"], dtype=np.int64)
            if codes.shape != (previous_dim, biases.size):
                raise ValueError(f"Layer {index} dimensions are inconsistent")
            weight_key, bias_key = f"w{index}", f"b{index}"
            arrays[weight_key], arrays[bias_key] = codes, biases
            dense_id, activation_id = f"dense{index}", f"act{index}"
            nodes.append({
                "id": dense_id, "order": len(nodes), "primitive": "neuron_block",
                "primitive_version": versions["neuron_block"],
                "input_shape": [None, previous_dim], "output_shape": [None, int(biases.size)],
                "parameters": {
                    "weights": {"archive": "params.npz", "key": weight_key, "dtype": "uint8", "layout": "input_output", "encoding": "pow2_code_v1"},
                    "bias": {"archive": "params.npz", "key": bias_key, "dtype": "int64_container", "encoded_width_bits": config.numerical.bias_bits, "scale_exponent": layer["accumulator_scale_exponent"]},
                },
                "integer_semantics": {
                    "input_scale_exponents": layer["input_scale_exponents"],
                    "accumulator_scale_exponent": layer["accumulator_scale_exponent"],
                    "accumulator_bits": layer["accumulator_bits"],
                    "required_accumulator_bits": layer["required_accumulator_bits"],
                    "conservative_accumulator_bound": layer["conservative_accumulator_bound"],
                    "alignment": "left_shift_product_to_common_accumulator_scale",
                    "partial_sum_order": "combine_all_input_tile_partials_then_add_bias_once",
                    "rounding": "nearest_ties_to_even", "overflow": "saturate",
                },
            })
            connections.append({"from": previous, "to": dense_id, "tensor_shape": [None, previous_dim]})
            primitive = layer["activation"]
            if primitive not in {"relu", "identity"}:
                raise ValueError(f"Unsupported dataplane activation {primitive!r}")
            nodes.append({
                "id": activation_id, "order": len(nodes), "primitive": primitive,
                "primitive_version": versions[primitive],
                "input_shape": [None, int(biases.size)], "output_shape": [None, int(biases.size)],
                "parameters": {},
                "integer_semantics": {
                    "output_scale_exponent": layer["output_scale_exponent"],
                    "output_bits": config.numerical.hidden_activation_bits if primitive == "relu" else layer["accumulator_bits"],
                },
            })
            connections.append({"from": dense_id, "to": activation_id, "tensor_shape": [None, int(biases.size)]})
            previous, previous_dim = activation_id, int(biases.size)
        np.savez_compressed(root / "params.npz", **arrays)
        graph = {
            "schema": {"identifier": "dataplaneml.software-primitive-graph", "version": "3.0.0"},
            "hardware_compatible": False,
            "primitive_catalogue": {"identifier": catalogue["catalogue_id"], "version": catalogue["catalogue_version"], "artifact": "primitives.json"},
            "graph": {
                "inputs": [{
                    "id": "input", "shape": [None, state.input_dim], "dtype": "float32_host",
                    "feature_order": state.feature_order, "integer_bits": config.numerical.input_bits,
                    "scale_exponents": state.input_scale_exponents,
                }],
                "nodes": nodes, "connections": connections,
                "outputs": [{"id": previous, "shape": [None, previous_dim], "semantics": "integer_logits"}],
            },
            "task": {
                "name": config.dataset.task, "type": state.task_type, "class_mapping": state.target_mapping,
                "decision": "logit_greater_than_or_equal_to_zero" if state.task_type == "binary_classification" else "argmax_lowest_index_on_tie",
                "probabilities": "host_sigmoid" if state.task_type == "binary_classification" else "host_softmax",
                "probability_cost_modeled": False,
            },
            "weight_encoding": {
                "storage_bytes": 1, "zero_code": 0,
                "positive": {"codes": [1, 11], "exponent_formula": "code - 9"},
                "negative": {"codes": [12, 22], "exponent_formula": "code - 20"},
                "other_codes": "invalid",
            },
            "numerical_configuration": settings["numerical"],
            "resource_estimate": resources,
            "provenance": {
                "candidate_id": candidate_id, "dataset": config.dataset.name,
                "partition_policy": "preserved_existing_train_validation_test",
                "configuration_artifact": "config.yaml",
                "selection_scope": "configured_pruning_candidates_after_structural_deduplication",
            },
        }
        (root / "graph.json").write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")
        (root / "config.yaml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
        yield root
        root.replace(destination)
