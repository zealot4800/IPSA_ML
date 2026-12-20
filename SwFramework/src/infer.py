from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cost import execute_integer_layers, logits_as_float, validate_weight_codes
from export import load_catalogue
from preprocess import PreprocessingState


def class_indices(integer_logits: np.ndarray, task_type: str) -> np.ndarray:
    if task_type == "binary_classification":
        return (integer_logits.reshape(-1) >= 0).astype(np.int64)
    return integer_logits.argmax(axis=1)  # NumPy chooses the lowest index on ties.


class Executor:
    def __init__(self, package_path: str | Path):
        self.path = Path(package_path)
        self.graph = json.loads((self.path / "graph.json").read_text(encoding="utf-8"))
        catalogue = load_catalogue(self.path / "primitives.json")
        available = {(item["identifier"], item["version"]) for item in catalogue["primitives"]}
        for node in self.graph["graph"]["nodes"]:
            if (node["primitive"], node["primitive_version"]) not in available:
                raise ValueError(f"Unavailable primitive/version for node {node['id']!r}")
        self.preprocessing = PreprocessingState.load(self.path / "preprocess.json")
        self.layers = self._load_layers()

    def _load_layers(self) -> list[dict[str, object]]:
        layers = []
        with np.load(self.path / "params.npz") as parameters:
            nodes = sorted(self.graph["graph"]["nodes"], key=lambda item: item["order"])
            if not nodes or len(nodes) % 2:
                raise ValueError("Primitive graph must contain dense/activation node pairs")
            for index in range(0, len(nodes), 2):
                dense, activation = nodes[index], nodes[index + 1]
                if dense["primitive"] != "neuron_block" or activation["primitive"] not in {"relu", "identity"}:
                    raise ValueError("Primitive graph is not a supported integer MLP")
                weight_ref, bias_ref = dense["parameters"]["weights"], dense["parameters"]["bias"]
                codes = parameters[weight_ref["key"]]
                validate_weight_codes(codes)
                biases = parameters[bias_ref["key"]].astype(np.int64)
                expected = (int(dense["input_shape"][-1]), int(dense["output_shape"][-1]))
                if codes.shape != expected or biases.shape != (expected[1],):
                    raise ValueError(f"Parameter dimensions do not match node {dense['id']!r}")
                semantics = dense["integer_semantics"]
                layers.append({
                    "weight_codes": codes, "bias_integers": biases,
                    "activation": activation["primitive"],
                    "accumulator_scale_exponent": semantics["accumulator_scale_exponent"],
                    "accumulator_bits": semantics["accumulator_bits"],
                    "output_scale_exponent": activation["integer_semantics"]["output_scale_exponent"],
                })
        return layers

    def execute(self, inputs: np.ndarray) -> tuple[np.ndarray, int]:
        return execute_integer_layers(inputs, self.layers, self.preprocessing.input_scale_exponents)

    def logits(self, inputs: np.ndarray) -> np.ndarray:
        integer_logits, exponent = self.execute(inputs)
        return logits_as_float(integer_logits, exponent)

    def classes(self, integer_logits: np.ndarray) -> np.ndarray:
        return class_indices(integer_logits, self.preprocessing.task_type)


def predict(package_path: str | Path, records: pd.DataFrame | list[dict[str, Any]], probabilities: bool = False):
    """Return predicted labels and, optionally, host-computed probabilities."""
    executor = Executor(package_path)
    frame = records if isinstance(records, pd.DataFrame) else pd.DataFrame.from_records(records)
    inputs, _ = executor.preprocessing.transform(frame, include_target=False)
    integer_logits, exponent = executor.execute(inputs)
    indices = executor.classes(integer_logits)
    labels = np.asarray(executor.preprocessing.class_names)[indices]
    if not probabilities:
        return labels
    logits = integer_logits.astype(np.float64) * (2.0 ** exponent)
    if executor.preprocessing.task_type == "binary_classification":
        flat = logits.reshape(-1)
        positive = np.empty(flat.size, dtype=np.float64)
        nonnegative = flat >= 0
        positive[nonnegative] = 1.0 / (1.0 + np.exp(-flat[nonnegative]))
        exponential = np.exp(flat[~nonnegative])
        positive[~nonnegative] = exponential / (1.0 + exponential)
        result = np.column_stack((1.0 - positive, positive))
    else:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exponential = np.exp(shifted)
        result = exponential / np.sum(exponential, axis=1, keepdims=True)
    return labels, result.astype(np.float32)
