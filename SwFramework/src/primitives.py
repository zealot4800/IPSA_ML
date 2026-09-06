from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np


def neuron_block(inputs: np.ndarray, weights: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return np.matmul(inputs, weights) + bias


def relu(inputs: np.ndarray) -> np.ndarray:
    return np.maximum(inputs, 0)


def sigmoid(inputs: np.ndarray) -> np.ndarray:
    positive = inputs >= 0
    result = np.empty_like(inputs, dtype=np.float32)
    result[positive] = 1 / (1 + np.exp(-inputs[positive]))
    exp_values = np.exp(inputs[~positive])
    result[~positive] = exp_values / (1 + exp_values)
    return result


def softmax(inputs: np.ndarray) -> np.ndarray:
    shifted = inputs - np.max(inputs, axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=-1, keepdims=True)


def identity(inputs: np.ndarray) -> np.ndarray:
    return inputs


REFERENCE_IMPLEMENTATIONS: dict[str, Callable[..., np.ndarray]] = {
    "neuron_block": neuron_block,
    "relu": relu,
    "sigmoid": sigmoid,
    "softmax": softmax,
    "identity": identity,
}


def load_catalogue(path: Path) -> dict:
    catalogue = json.loads(path.read_text(encoding="utf-8"))
    for primitive in catalogue.get("primitives", []):
        implementation = primitive.get("reference_implementation")
        if implementation not in REFERENCE_IMPLEMENTATIONS:
            raise ValueError(f"Unknown primitive reference implementation: {implementation!r}")
    return catalogue
