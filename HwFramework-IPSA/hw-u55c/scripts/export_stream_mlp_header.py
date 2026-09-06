#!/usr/bin/env python3
"""Serialize Step 1 compiler output for the synthesized U55C MLP primitive."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct


MAGIC = 0x44504D4C
VERSION = 1
MAX_CONTEXTS = 12
MAX_INPUTS = 256
MAX_NEURONS = 32
MAX_VALUES = 256
MAX_WEIGHTS = 65536
MAX_BIASES = MAX_CONTEXTS * MAX_NEURONS
HEADER_WORDS = 7
CONTEXT_WORDS = 12
SCALE_BASE = HEADER_WORDS + MAX_CONTEXTS * CONTEXT_WORDS
CONFIG_WORDS = SCALE_BASE + MAX_CONTEXTS * MAX_INPUTS


def fail(message: str) -> None:
    raise ValueError(message)


def referenced_contexts(processors: dict) -> list[int]:
    result: list[tuple[int, int]] = []
    for key, processor in processors.items():
        if not key.startswith("processor_") or not isinstance(processor, dict):
            continue
        found: list[int] = []

        def walk(value: object) -> None:
            if isinstance(value, dict):
                if value.get("op") == "npb":
                    right = value.get("right")
                    if isinstance(right, dict) and right.get("type") == "CONST":
                        found.append(int(right["value"]))
                for child in value.values():
                    walk(child)
            elif isinstance(value, list):
                for child in value:
                    walk(child)

        walk(processor.get("executor"))
        if len(found) > 1:
            fail(f"{key} contains multiple neuron contexts")
        if found:
            result.append((int(processor["id"]), found[0]))
    return [context for _, context in sorted(result)]


def serialize(compiled_dir: Path, output_dir: Path) -> None:
    metadata_path = compiled_dir / "metadata_context.json"
    processor_path = compiled_dir / "processor.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    processors = json.loads(processor_path.read_text(encoding="utf-8"))
    contexts = sorted(metadata["neuron_primitive_contexts"], key=lambda item: int(item["id"]))
    if not contexts or len(contexts) > MAX_CONTEXTS:
        fail("context count exceeds synthesized capacity")
    ids = [int(context["id"]) for context in contexts]
    if ids != list(range(len(contexts))) or referenced_contexts(processors) != ids:
        fail("processor placement and neuron context order disagree")

    model_input = metadata["model_io"]["input"]
    input_count = len(model_input["feature_order"])
    if input_count == 0 or input_count > MAX_VALUES:
        fail("input dimension exceeds synthesized capacity")

    config = [0] * CONFIG_WORDS
    weights: list[int] = []
    biases: list[int] = []
    config[0:7] = [MAGIC, VERSION, len(contexts), input_count, 0, 0, 0]
    prior_layer = -1
    expected_inputs = input_count
    prior_layer_outputs = 0
    next_output_begin = 0
    for index, context in enumerate(contexts):
        required = {
            "layer_index", "num_inputs", "num_neurons", "layer_output_neurons",
            "output_begin", "weights", "biases", "input_scale_exponents",
            "accumulator_scale_exponent", "accumulator_bitwidth",
            "output_scale_exponent", "activation", "classification",
            "weight_encoding", "rounding", "overflow",
        }
        missing = sorted(required - context.keys())
        if missing:
            fail(f"context {index} is missing {', '.join(missing)}")
        layer = int(context["layer_index"])
        inputs = int(context["num_inputs"])
        outputs = int(context["num_neurons"])
        layer_outputs = int(context["layer_output_neurons"])
        output_begin = int(context["output_begin"])
        accumulator_bits = int(context["accumulator_bitwidth"])
        if layer < prior_layer or inputs <= 0 or inputs > MAX_INPUTS or outputs <= 0 or outputs > MAX_NEURONS:
            fail(f"context {index} exceeds synthesized dimensions")
        if layer_outputs <= 0 or layer_outputs > MAX_VALUES or output_begin + outputs > layer_outputs:
            fail(f"context {index} has invalid output placement")
        if accumulator_bits < 2 or accumulator_bits > 63:
            fail(f"context {index} accumulator width is unsupported")
        if index == 0:
            if layer != 0 or inputs != expected_inputs or output_begin != 0:
                fail("first context does not match model input")
        elif layer == prior_layer:
            if inputs != expected_inputs or layer_outputs != prior_layer_outputs or output_begin != next_output_begin:
                fail(f"context {index} is not the next output chunk")
        else:
            if layer != prior_layer + 1 or next_output_begin != prior_layer_outputs or inputs != prior_layer_outputs or output_begin != 0:
                fail(f"context {index} breaks layer dependencies")
            expected_inputs = prior_layer_outputs
        if context["weight_encoding"] != "pow2_code_v1" or context["rounding"] != "nearest_even" or context["overflow"] != "saturate":
            fail(f"context {index} numerical contract is unsupported")
        activation = {"none": 0, "identity": 0, "relu": 1}.get(context["activation"])
        classification = {"none": 0, "binary_threshold": 1, "multiclass_argmax": 2}.get(context["classification"])
        if activation is None or classification is None:
            fail(f"context {index} operation is unsupported")
        if classification and (index + 1 != len(contexts) or activation != 0):
            fail("classification must be the final identity context")
        if classification == 1 and outputs != 1:
            fail("binary threshold requires exactly one output")
        codes = [int(value) for value in context["weights"]]
        bias_values = [int(value) for value in context["biases"]]
        scales = [int(value) for value in context["input_scale_exponents"]]
        if len(codes) != inputs * outputs or any(code < 0 or code > 22 for code in codes):
            fail(f"context {index} weight encoding is invalid")
        if len(bias_values) != outputs or len(scales) != inputs:
            fail(f"context {index} parameter dimensions are invalid")
        if len(weights) + len(codes) > MAX_WEIGHTS or len(biases) + len(bias_values) > MAX_BIASES:
            fail("model parameters exceed synthesized memory")
        base = HEADER_WORDS + index * CONTEXT_WORDS
        config[base : base + CONTEXT_WORDS] = [
            layer, inputs, outputs, layer_outputs, output_begin, len(weights), len(biases),
            activation, classification, int(context["accumulator_scale_exponent"]) & 0xFFFFFFFF,
            accumulator_bits, int(context["output_scale_exponent"]) & 0xFFFFFFFF,
        ]
        for scale_index, scale in enumerate(scales):
            config[SCALE_BASE + index * MAX_INPUTS + scale_index] = scale & 0xFFFFFFFF
        weights.extend(codes)
        biases.extend(bias_values)
        config[6] = classification or config[6]
        prior_layer = layer
        prior_layer_outputs = layer_outputs
        next_output_begin = output_begin + outputs
    if config[6] == 0:
        fail("compiled model has no classification context")
    if next_output_begin != prior_layer_outputs:
        fail("final layer output chunks are incomplete")
    config[4] = len(weights)
    config[5] = len(biases)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "model_config.bin").write_bytes(struct.pack(f"<{len(config)}I", *config))
    (output_dir / "weight_codes.bin").write_bytes(bytes(weights))
    (output_dir / "biases.bin").write_bytes(struct.pack(f"<{len(biases)}q", *biases))
    print(f"serialized contexts={len(contexts)} weights={len(weights)} biases={len(biases)}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("compiled_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    try:
        serialize(args.compiled_dir, args.output_dir)
    except (KeyError, OSError, TypeError, ValueError, struct.error) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
