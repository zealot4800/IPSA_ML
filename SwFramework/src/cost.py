from __future__ import annotations

from dataclasses import asdict
from math import ceil, log2
from typing import Any

import numpy as np

from config import Numerical, Target


def encode_power2_weights(weights: np.ndarray, numerical: Numerical) -> np.ndarray:
    values = np.asarray(weights, dtype=np.float32)
    codes = np.zeros(values.shape, dtype=np.uint8)
    nonzero = values != 0
    if np.any(nonzero):
        exponent = np.rint(np.log2(np.abs(values[nonzero]))).astype(np.int64)
        if np.any((exponent < numerical.weight_min_exponent) | (exponent > numerical.weight_max_exponent)):
            raise ValueError("Quantized weight exponent is outside [-8, 2]")
        reconstructed = np.sign(values[nonzero]) * np.power(2.0, exponent)
        if not np.array_equal(reconstructed.astype(np.float32), values[nonzero]):
            raise ValueError("A final weight is neither zero nor an exact signed power of two")
        codes[nonzero] = np.where(values[nonzero] > 0, exponent + 9, exponent + 20).astype(np.uint8)
    return codes


def decode_power2_weights(codes: np.ndarray) -> np.ndarray:
    encoded = np.asarray(codes)
    if encoded.dtype != np.uint8:
        raise ValueError("Power-of-two weights must use one-byte unsigned codes")
    if np.any(encoded > 22):
        invalid = int(encoded[encoded > 22][0])
        raise ValueError(f"Invalid one-byte power-of-two weight code: {invalid}")
    result = np.zeros(encoded.shape, dtype=np.float32)
    positive = (encoded >= 1) & (encoded <= 11)
    negative = (encoded >= 12) & (encoded <= 22)
    result[positive] = np.power(2.0, encoded[positive].astype(np.int16) - 9)
    result[negative] = -np.power(2.0, encoded[negative].astype(np.int16) - 20)
    return result


def quantize_to_integer(values: np.ndarray, scale_exponents: np.ndarray, bits: int) -> np.ndarray:
    scales = np.power(2.0, np.asarray(scale_exponents, dtype=np.float64))
    integers = np.rint(np.asarray(values, dtype=np.float64) / scales)
    return _saturate(integers.astype(np.int64), bits)


def _saturate(values: np.ndarray, bits: int) -> np.ndarray:
    if bits > 63:
        raise OverflowError(f"Integer execution currently supports accumulator widths up to 63 bits, requested {bits}")
    return np.clip(values, -(2 ** (bits - 1)), 2 ** (bits - 1) - 1).astype(np.int64)


def _requantize(values: np.ndarray, source_exponent: int, target_exponent: int, bits: int) -> np.ndarray:
    shift = target_exponent - source_exponent
    if shift > 0:
        magnitude = np.abs(values)
        quotient = magnitude >> shift
        remainder = magnitude - (quotient << shift)
        half = 1 << (shift - 1)
        increment = (remainder > half) | ((remainder == half) & ((quotient & 1) == 1))
        values = np.sign(values) * (quotient + increment.astype(np.int64))
    elif shift < 0:
        values = values << (-shift)
    return _saturate(values, bits)


def _weight_components(codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    signs = np.zeros(codes.shape, dtype=np.int64)
    exponents = np.zeros(codes.shape, dtype=np.int64)
    positive = (codes >= 1) & (codes <= 11)
    negative = (codes >= 12) & (codes <= 22)
    signs[positive], signs[negative] = 1, -1
    exponents[positive] = codes[positive].astype(np.int64) - 9
    exponents[negative] = codes[negative].astype(np.int64) - 20
    return signs, exponents


def execute_integer_layers(inputs: np.ndarray, layers: list[dict[str, Any]], input_scale_exponents: list[int]) -> tuple[np.ndarray, int]:
    scale_exponents = np.asarray(input_scale_exponents, dtype=np.int64)
    integers = quantize_to_integer(inputs, scale_exponents, 16)
    output_exponent = 0
    for layer_index, layer in enumerate(layers):
        codes = np.asarray(layer["weight_codes"], dtype=np.uint8)
        if np.any(codes > 22):
            raise ValueError(f"Invalid weight code in layer {layer_index}")
        signs, weight_exponents = _weight_components(codes)
        accumulator_exponent = int(layer["accumulator_scale_exponent"])
        accumulator = np.zeros((integers.shape[0], codes.shape[1]), dtype=np.int64)
        for input_index in range(codes.shape[0]):
            shift = scale_exponents[input_index] + weight_exponents[input_index] - accumulator_exponent
            if np.any(shift < 0):
                raise ValueError("Integer products are not aligned to a common accumulator scale")
            factors = signs[input_index] * np.left_shift(np.ones(codes.shape[1], dtype=np.int64), shift)
            accumulator += integers[:, input_index, None] * factors[None, :]
        # Tile partial sums are reduced before this single bias addition.
        accumulator += np.asarray(layer["bias_integers"], dtype=np.int64)
        accumulator = _saturate(accumulator, int(layer["accumulator_bits"]))
        output_exponent = accumulator_exponent
        if layer["activation"] == "relu":
            accumulator = np.maximum(accumulator, 0)
            output_exponent = int(layer["output_scale_exponent"])
            accumulator = _requantize(accumulator, accumulator_exponent, output_exponent, 16)
            scale_exponents = np.full(codes.shape[1], output_exponent, dtype=np.int64)
        elif layer["activation"] != "identity":
            raise ValueError(f"Unsupported integer activation {layer['activation']!r}")
        integers = accumulator
    return integers, output_exponent


def logits_as_float(integer_logits: np.ndarray, scale_exponent: int) -> np.ndarray:
    return (integer_logits.astype(np.float64) * (2.0 ** scale_exponent)).astype(np.float32)


def finalize_numerical_layers(
    raw_layers: list[dict[str, Any]], input_scale_exponents: list[int], input_integer_bounds: list[int], numerical: Numerical,
) -> list[dict[str, Any]]:
    current_scales = tuple(input_scale_exponents)
    current_bounds = tuple(input_integer_bounds)
    finalized = []
    for index, raw in enumerate(raw_layers):
        codes = encode_power2_weights(raw["weights"], numerical)
        signs, exponents = _weight_components(codes)
        accumulator_exponent = min(current_scales) + numerical.weight_min_exponent
        if accumulator_exponent != int(raw["qat_accumulator_scale_exponent"]):
            raise RuntimeError("Export accumulator scale differs from the scale emulated during QAT")
        bias_limit = 2 ** (numerical.bias_bits - 1) - 1
        bias_integers = np.clip(
            np.rint(np.asarray(raw["bias"], dtype=np.float64) / (2.0 ** accumulator_exponent)),
            -2 ** (numerical.bias_bits - 1), bias_limit,
        ).astype(np.int64)
        bounds = np.abs(bias_integers).astype(object)
        for input_index, bound in enumerate(current_bounds):
            shift = np.asarray(current_scales[input_index] + exponents[input_index] - accumulator_exponent, dtype=np.int64)
            aligned_factors = np.asarray([1 << int(value) for value in shift], dtype=object)
            bounds += int(bound) * np.abs(signs[input_index]).astype(object) * aligned_factors
        maximum_bound = max(int(value) for value in bounds)
        required_bits = max(2, int(ceil(log2(maximum_bound + 1))) + 1) if maximum_bound else 2
        accumulator_bits = max(numerical.initial_accumulator_bits, required_bits)
        if accumulator_bits > int(raw["qat_accumulator_bits"]):
            raise RuntimeError("Post-QAT accumulator bound exceeds the width emulated during QAT")
        finalized.append({
            "weight_codes": codes, "bias_integers": bias_integers,
            "activation": raw["activation"], "input_scale_exponents": list(current_scales),
            "accumulator_scale_exponent": accumulator_exponent, "accumulator_bits": accumulator_bits,
            "required_accumulator_bits": required_bits,
            "conservative_accumulator_bound": maximum_bound,
            "output_scale_exponent": raw.get("output_scale_exponent"),
        })
        if raw["activation"] == "relu":
            current_scales = (int(raw["output_scale_exponent"]),) * codes.shape[1]
            current_bounds = (32767,) * codes.shape[1]
    return finalized


def estimate_resources(layers: list[dict[str, Any]], input_dimension: int, numerical: Numerical, target: Target) -> dict[str, Any]:
    total_tiles = 0
    parameter_bytes = 0
    peak_intermediate_bytes = 0
    latency = 0
    schedule = []
    for index, layer in enumerate(layers):
        inputs, outputs = layer["weight_codes"].shape
        input_tiles = ceil(inputs / target.tile_input_capacity)
        output_tiles = ceil(outputs / target.tile_output_capacity)
        base_tiles = input_tiles * output_tiles
        width_factor = ceil(int(layer["accumulator_bits"]) / numerical.initial_accumulator_bits)
        charged_tiles = base_tiles * width_factor
        total_tiles += charged_tiles
        padded_inputs = input_tiles * target.tile_input_capacity
        padded_outputs = output_tiles * target.tile_output_capacity
        accumulator_bytes = ceil(int(layer["accumulator_bits"]) / 8)
        parameter_bytes += padded_inputs * padded_outputs * numerical.weight_storage_bytes
        parameter_bytes += padded_outputs * ceil(numerical.bias_bits / 8)
        input_buffer = padded_inputs * 2
        partial_sum_buffer = input_tiles * padded_outputs * accumulator_bytes
        output_buffer = padded_outputs * (2 if layer["activation"] == "relu" else accumulator_bytes)
        live_bytes = input_buffer + partial_sum_buffer + output_buffer
        # With II=1 all layer stages may be live concurrently, so charge every stage buffer.
        peak_intermediate_bytes += live_bytes
        reduction_levels = int(ceil(log2(input_tiles))) if input_tiles > 1 else 0
        ops = target.operation_latency_cycles
        layer_latency = (
            ops["product"] + reduction_levels * ops["partial_sum_reduction"] + ops["bias_add"] +
            (ops["requantization"] + ops["relu"] if layer["activation"] == "relu" else ops["output_register"])
        )
        latency += layer_latency
        schedule.append({
            "layer": index, "input_width": inputs, "output_width": outputs,
            "tiles_formula": (
                f"ceil({inputs}/{target.tile_input_capacity})*"
                f"ceil({outputs}/{target.tile_output_capacity})"
            ),
            "accumulator_width_factor": width_factor, "charged_tile_count": charged_tiles,
            "partial_sums_per_output": input_tiles, "reduction_levels": reduction_levels,
            "bias_additions_per_output": 1, "live_intermediate_bytes": live_bytes,
            "latency_cycles": layer_latency,
        })
    # Scale exponents, accumulator metadata, and the fixed code-map header are configuration storage.
    parameter_configuration_bytes = input_dimension * 2 + len(layers) * 7 + 23
    parameter_bytes += parameter_configuration_bytes
    initiation_interval = target.arithmetic_reuse_factor if target.timing_model_resolved else None
    failures = []
    if total_tiles > target.max_computational_tiles:
        failures.append("computational_tiles")
    if parameter_bytes > target.max_parameter_bytes:
        failures.append("parameter_bytes")
    if peak_intermediate_bytes > target.max_intermediate_bytes:
        failures.append("intermediate_bytes")
    if not target.timing_model_resolved:
        failures.append("timing_feasibility_unresolved")
    else:
        if latency > target.max_latency_cycles:
            failures.append("compute_latency_cycles")
        if initiation_interval != target.required_initiation_interval_cycles:
            failures.append("initiation_interval")
    normalized = {
        "tiles": total_tiles / target.max_computational_tiles,
        "parameter_bytes": parameter_bytes / target.max_parameter_bytes,
        "intermediate_bytes": peak_intermediate_bytes / target.max_intermediate_bytes,
    }
    return {
        "tile_count": total_tiles, "parameter_bytes": parameter_bytes,
        "peak_intermediate_bytes": peak_intermediate_bytes,
        "parameter_configuration_bytes": parameter_configuration_bytes,
        "normalized_utilization": normalized, "normalized_cost": max(normalized.values()),
        "modeled_latency_cycles": latency, "modeled_initiation_interval": initiation_interval,
        "timing_feasibility": "resolved" if target.timing_model_resolved else "unresolved",
        "feasible": not failures, "constraint_failures": failures,
        "pipeline_schedule": schedule,
        "profile": {
            **asdict(target),
            "capacity_interpretation": "analytical occupied-capacity proxies, not measured FPGA resources",
            "accumulator_width_cost": "each started 40-bit word slice charges one tile-capacity unit",
            "partial_sum_policy": "one partial sum per input tile is buffered and reduced before one bias addition",
            "pipeline_policy": "all charged tiles instantiated, reuse factor 1, and all concurrently live layer-stage buffers summed",
            "physical_resource_savings_claimed": False,
        },
    }
