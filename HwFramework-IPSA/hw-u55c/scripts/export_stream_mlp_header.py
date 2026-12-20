#!/usr/bin/env python3
"""Serialize jointly tiled compiler output for the synthesized U55C MLP primitive."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct


MAGIC = 0x44504D4C
VERSION = 3
MAX_CONTEXTS = 12
MAX_INPUTS = 256
MAX_NEURONS = 32
MAX_VALUES = 256
MAX_WEIGHTS = 65536
MAX_BIASES = MAX_CONTEXTS * MAX_NEURONS
HEADER_WORDS = 9
CONTEXT_WORDS = 14
SCALE_BASE = HEADER_WORDS + MAX_CONTEXTS * CONTEXT_WORDS
CONFIG_WORDS = SCALE_BASE + MAX_CONTEXTS * MAX_INPUTS


def fail(message: str) -> None:
    raise ValueError(message)


def referenced_contexts(processors: dict) -> list[int]:
    stages: dict[int, tuple[int, int]] = {}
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
            stage = int(processor["id"])
            if stage in stages:
                fail(f"duplicate processor ID {stage}")
            stages[stage] = (found[0], int(processor["next_proc"]))
    result = []
    stage = 0
    while stage != -1:
        if stage not in stages:
            fail(f"processor chain is missing stage {stage} or contains a cycle")
        context, stage = stages.pop(stage)
        result.append(context)
    if stages:
        fail("processor chain leaves neuron contexts unvisited")
    return result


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
    block_inputs = int(metadata["placement"]["npb_input_capacity"])
    block_outputs = int(metadata["placement"]["npb_neuron_capacity"])
    if not 0 < block_inputs <= MAX_INPUTS or not 0 < block_outputs <= MAX_NEURONS:
        fail("fixed NPB exceeds synthesized dimensions")

    config = [0] * CONFIG_WORDS
    weights: list[int] = []
    biases: list[int] = []
    config[:HEADER_WORDS] = [MAGIC, VERSION, len(contexts), input_count, 0, 0, 0, block_inputs, block_outputs]
    prior_layer = -1
    layer_inputs = input_count
    layer_outputs = 0
    layer_classification = 0
    layer_numerics = None
    next_output = next_input = group_outputs = 0
    partial_bounds = []
    for index, context in enumerate(contexts):
        layer = int(context["layer_index"])
        if int(context["num_inputs"]) != block_inputs or int(context["num_neurons"]) != block_outputs:
            fail(f"context {index} changes fixed NPB dimensions")
        inputs = int(context["valid_input_count"])
        outputs = int(context["valid_neuron_count"])
        input_begin = int(context["input_begin"])
        output_begin = int(context["output_begin"])
        accumulator_bits = int(context["accumulator_bitwidth"])
        acc_scale = int(context["accumulator_scale_exponent"])
        out_scale = int(context["output_scale_exponent"])
        numerics = (acc_scale, out_scale, accumulator_bits, context["activation"])
        if layer != prior_layer:
            if layer != prior_layer + 1 or next_input != 0 or next_output != layer_outputs or layer_classification:
                fail(f"context {index} breaks layer dependencies")
            if index:
                layer_inputs = layer_outputs
            layer_outputs = int(context["layer_output_neurons"])
            layer_classification = {"none": 0, "binary_threshold": 1, "multiclass_argmax": 2}.get(context["classification"])
            layer_numerics = numerics
            next_output = 0
        if numerics != layer_numerics or not -62 <= out_scale - acc_scale <= 62:
            fail(f"context {index} changes layer arithmetic or has an unsafe output scale")
        if (not 0 < inputs <= block_inputs or not 0 < outputs <= block_outputs or
                not 0 < layer_outputs <= MAX_VALUES or not 2 <= accumulator_bits <= 63):
            fail(f"context {index} exceeds synthesized dimensions or widths")
        if (int(context["layer_input_count"]) != layer_inputs or int(context["layer_output_neurons"]) != layer_outputs or
                input_begin != next_input or output_begin != next_output or input_begin + inputs > layer_inputs or
                output_begin + outputs > layer_outputs):
            fail(f"context {index} has invalid tile offsets")
        if input_begin == 0:
            group_outputs = outputs
            partial_bounds = [0] * outputs
        if outputs != group_outputs:
            fail(f"context {index} changes neuron group size before it is complete")
        complete = input_begin + inputs == layer_inputs

        if context["weight_encoding"] != "pow2_code_v1" or context["rounding"] != "nearest_even" or context["overflow"] != "saturate":
            fail(f"context {index} numerical contract is unsupported")
        activation = {"none": 0, "identity": 0, "relu": 1}.get(context["activation"])
        classification = {"none": 0, "binary_threshold": 1, "multiclass_argmax": 2}.get(context["classification"])
        if activation is None or classification is None or classification != layer_classification:
            fail(f"context {index} operation is unsupported or changes classification within a layer")
        if classification and (activation != 0 or (classification == 1 and layer_outputs != 1)):
            fail(f"context {index} has invalid classification dimensions or activation")

        codes = [int(value) for value in context["weights"]]
        bias_values = [int(value) for value in context["biases"]]
        scales = [int(value) for value in context["input_scale_exponents"]]
        if len(codes) != block_inputs * block_outputs or any(code < 0 or code > 22 for code in codes):
            fail(f"context {index} weight encoding is invalid")
        if len(bias_values) != block_outputs or len(scales) != block_inputs:
            fail(f"context {index} parameter dimensions are invalid")
        if any(bias_values[outputs if complete else 0:]) or any(scales[inputs:]):
            fail(f"context {index} bias and scale padding must be zero")
        for output in range(block_outputs):
            for column, scale in enumerate(scales):
                code = codes[output * block_inputs + column]
                if code:
                    if output >= outputs or column >= inputs:
                        fail(f"context {index} weight padding must be zero")
                    shift = scale + code - (9 if code < 12 else 20) - acc_scale
                    if not 0 <= shift <= 62:
                        fail(f"context {index} has an unsafe weight alignment")
                    partial_bounds[output] += 32768 << shift
            if output < outputs and not complete and partial_bounds[output] > (1 << 63) - 1:
                fail(f"context {index} exceeds the signed partial-sum width")
        if len(weights) + len(codes) > MAX_WEIGHTS or len(biases) + len(bias_values) > MAX_BIASES:
            fail("model parameters exceed synthesized memory")

        base = HEADER_WORDS + index * CONTEXT_WORDS
        config[base : base + CONTEXT_WORDS] = [
            layer, inputs, outputs, layer_outputs, output_begin, len(weights), len(biases),
            activation, classification, acc_scale & 0xFFFFFFFF,
            accumulator_bits, out_scale & 0xFFFFFFFF,
            layer_inputs, input_begin,
        ]
        for scale_index, scale in enumerate(scales):
            config[SCALE_BASE + index * MAX_INPUTS + scale_index] = scale & 0xFFFFFFFF
        weights.extend(codes)
        biases.extend(bias_values)
        prior_layer = layer
        next_input = 0 if complete else input_begin + inputs
        if complete:
            next_output += outputs
    if not layer_classification or next_input != 0 or next_output != layer_outputs:
        fail("compiled model must end in a complete classification layer")
    config[6] = layer_classification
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
