from __future__ import annotations

from math import ceil, log2
from typing import Any, Callable, Iterator

import numpy as np

from config import Architecture, Numerical, QAT
from model import dense_layers, require_tensorflow


BatchFactory = Callable[[], Iterator[tuple[np.ndarray, np.ndarray]]]


def power2_quantize_ste(weights: Any, numerical: Numerical) -> Any:
    tf = require_tensorflow()
    magnitude = tf.abs(weights)
    safe = tf.maximum(magnitude, tf.cast(numerical.weight_zero_threshold, weights.dtype))
    exponent = tf.clip_by_value(
        tf.round(tf.math.log(safe) / tf.math.log(tf.cast(2.0, weights.dtype))),
        numerical.weight_min_exponent,
        numerical.weight_max_exponent,
    )
    quantized = tf.sign(weights) * tf.pow(tf.cast(2.0, weights.dtype), exponent)
    quantized = tf.where(magnitude < numerical.weight_zero_threshold, tf.zeros_like(quantized), quantized)
    return weights + tf.stop_gradient(quantized - weights)


def power2_quantize_numpy(weights: np.ndarray, numerical: Numerical) -> np.ndarray:
    result = np.zeros_like(weights, dtype=np.float32)
    mask = np.abs(weights) >= numerical.weight_zero_threshold
    exponent = np.clip(
        np.rint(np.log2(np.abs(weights[mask]))),
        numerical.weight_min_exponent,
        numerical.weight_max_exponent,
    )
    result[mask] = np.sign(weights[mask]) * np.power(2.0, exponent)
    return result


def _fake_quantize(tf: Any, values: Any, scale_exponents: Any, bits: int) -> Any:
    scales = tf.pow(tf.cast(2.0, values.dtype), tf.cast(scale_exponents, values.dtype))
    integers = tf.round(values / scales)
    minimum = tf.cast(-(2 ** (bits - 1)), values.dtype)
    maximum = tf.cast(2 ** (bits - 1) - 1, values.dtype)
    quantized = tf.clip_by_value(integers, minimum, maximum) * scales
    return values + tf.stop_gradient(quantized - values)


def calibrate_hidden_scale_exponents(model: Any, train_batches: BatchFactory, bits: int) -> tuple[int, ...]:
    tf = require_tensorflow()
    hidden = dense_layers(model)[:-1]
    observer = tf.keras.Model(model.input, [layer.output for layer in hidden])
    maxima = np.zeros(len(hidden), dtype=np.float64)
    for inputs, _ in train_batches():
        outputs = observer(inputs, training=False)
        if len(hidden) == 1:
            outputs = [outputs]
        for index, output in enumerate(outputs):
            maxima[index] = max(maxima[index], float(np.max(np.abs(np.asarray(output)), initial=0.0)))
    return tuple(_scale_exponent(value, bits) for value in maxima)


def _scale_exponent(maximum: float, bits: int) -> int:
    return 0 if maximum <= 0 else int(ceil(log2(maximum / (2 ** (bits - 1) - 1))))


def conservative_accumulator_plan(
    input_scale_exponents: tuple[int, ...], input_bounds: tuple[int, ...], numerical: Numerical,
) -> tuple[int, int]:
    accumulator_exponent = min(input_scale_exponents) + numerical.weight_min_exponent
    contribution = 0
    for scale_exponent, bound in zip(input_scale_exponents, input_bounds):
        shift = scale_exponent + numerical.weight_max_exponent - accumulator_exponent
        contribution += int(bound) * (2 ** shift)
    maximum_bias = 2 ** (numerical.bias_bits - 1)
    required_bits = max(2, int(ceil(log2(contribution + maximum_bias + 1))) + 1)
    width = max(numerical.initial_accumulator_bits, required_bits)
    if width > 53:
        raise RuntimeError(f"Conservative accumulator width {width} exceeds exact float64 QAT emulation capacity")
    return accumulator_exponent, width


def initialize_qat_model(
    source: Any,
    architecture: Architecture,
    hidden_scale_exponents: tuple[int, ...],
    input_scale_exponents: tuple[int, ...],
    input_integer_bounds: tuple[int, ...],
    numerical: Numerical,
    qat: QAT,
) -> Any:
    tf = require_tensorflow()

    class InputQuantizer(tf.keras.layers.Layer):
        def __init__(self, scale_exponents: tuple[int, ...], bits: int, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.scale_exponents = scale_exponents
            self.bits = bits

        def call(self, inputs: Any) -> Any:
            return _fake_quantize(tf, inputs, tf.constant(self.scale_exponents), self.bits)

    class IntegerAwareDense(tf.keras.layers.Layer):
        def __init__(self, units: int, input_scales: tuple[int, ...], accumulator_scale: int,
                     accumulator_bits: int, output_scale: int | None, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.units = int(units)
            self.input_scale_exponents = input_scales
            self.accumulator_scale_exponent = int(accumulator_scale)
            self.accumulator_bits = int(accumulator_bits)
            self.output_scale_exponent = output_scale
            self.activation_name = "relu" if output_scale is not None else "identity"

        def build(self, input_shape: Any) -> None:
            self.kernel = self.add_weight(name="kernel", shape=(int(input_shape[-1]), self.units), initializer="glorot_uniform")
            self.bias = self.add_weight(name="bias", shape=(self.units,), initializer="zeros")

        def call(self, inputs: Any) -> Any:
            kernel = tf.cast(power2_quantize_ste(self.kernel, numerical), tf.float64)
            exponent = tf.constant(self.accumulator_scale_exponent)
            bias = _fake_quantize(tf, tf.cast(self.bias, tf.float64), exponent, numerical.bias_bits)
            output = tf.linalg.matmul(tf.cast(inputs, tf.float64), kernel) + bias
            output = _fake_quantize(tf, output, exponent, self.accumulator_bits)
            if self.output_scale_exponent is not None:
                output = tf.nn.relu(output)
                output = _fake_quantize(tf, output, tf.constant(self.output_scale_exponent), numerical.hidden_activation_bits)
            return output

        def quantized_weights(self) -> tuple[np.ndarray, np.ndarray]:
            return power2_quantize_numpy(self.kernel.numpy(), numerical), self.bias.numpy().astype(np.float32)

    layers: list[Any] = [
        tf.keras.layers.Input(shape=(int(source.input_shape[-1]),), name="features"),
        InputQuantizer(input_scale_exponents, numerical.input_bits, name="input_quantizer"),
    ]
    current_scales = input_scale_exponents
    current_bounds = input_integer_bounds
    output_width = int(source.output_shape[-1])
    for index, width in enumerate((*architecture.hidden_widths, output_width)):
        accumulator_exponent, accumulator_bits = conservative_accumulator_plan(
            current_scales, current_bounds, numerical
        )
        is_output = index == len(architecture.hidden_widths)
        output_scale = None if is_output else hidden_scale_exponents[index]
        layers.append(IntegerAwareDense(
            width, current_scales, accumulator_exponent, accumulator_bits, output_scale,
            name="output" if is_output else f"hidden_{index}",
        ))
        if not is_output:
            current_scales = (output_scale,) * width
            current_bounds = (2 ** (numerical.hidden_activation_bits - 1) - 1,) * width
    model = tf.keras.Sequential(layers, name="integer_aware_power2_mlp")
    if source.output_shape[-1] == 1:
        loss = tf.keras.losses.BinaryCrossentropy(from_logits=True)
        metric = tf.keras.metrics.BinaryAccuracy(threshold=0.0, name="accuracy")
    else:
        loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
        metric = tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")
    model.compile(optimizer=tf.keras.optimizers.Adam(qat.learning_rate), loss=loss, metrics=[metric])
    source_layers = dense_layers(source)
    target_layers = [layer for layer in model.layers if isinstance(layer, IntegerAwareDense)]
    if len(source_layers) != len(target_layers):
        raise ValueError("Source and QAT layer counts differ")
    for source_layer, target_layer in zip(source_layers, target_layers):
        target_layer.set_weights(source_layer.get_weights())
    return model
