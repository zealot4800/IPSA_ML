#pragma once

#include <ap_axi_sdata.h>
#include <ap_int.h>
#include <hls_stream.h>

#include "model_config.hpp"

static constexpr unsigned STREAM_WORD_BITS = 512;
static constexpr unsigned STREAM_WORD_BYTES = STREAM_WORD_BITS / 8;
using packet_axis_t = ap_axiu<STREAM_WORD_BITS, 0, 0, 0>;

#define STREAM_MAC_R2R1 0x000000000101ULL
#define STREAM_MAC_R2R3 0x000000000201ULL
#define STREAM_MAC_R1 0x000000000150ULL
#define STREAM_MAC_R3 0x000000000250ULL
#define STREAM_IP_R1 0x0a000132U
#define STREAM_IP_R3 0x0a000232U

static ap_uint<8> stream_get_byte(ap_uint<STREAM_WORD_BITS> word, unsigned off) {
#pragma HLS INLINE
    return word.range(off * 8 + 7, off * 8);
}

static void stream_set_byte(ap_uint<STREAM_WORD_BITS> &word, unsigned off, ap_uint<8> value) {
#pragma HLS INLINE
    word.range(off * 8 + 7, off * 8) = value;
}

static ap_uint<16> stream_read_be16(ap_uint<STREAM_WORD_BITS> word, unsigned off) {
#pragma HLS INLINE
    return (ap_uint<16>(stream_get_byte(word, off)) << 8) | stream_get_byte(word, off + 1);
}

static ap_uint<32> stream_read_be32(ap_uint<STREAM_WORD_BITS> word, unsigned off) {
#pragma HLS INLINE
    return (ap_uint<32>(stream_get_byte(word, off)) << 24) |
           (ap_uint<32>(stream_get_byte(word, off + 1)) << 16) |
           (ap_uint<32>(stream_get_byte(word, off + 2)) << 8) |
           stream_get_byte(word, off + 3);
}

static void stream_write_be16(ap_uint<STREAM_WORD_BITS> &word, unsigned off, ap_uint<16> value) {
#pragma HLS INLINE
    stream_set_byte(word, off, value.range(15, 8));
    stream_set_byte(word, off + 1, value.range(7, 0));
}

static void stream_write_be48(ap_uint<STREAM_WORD_BITS> &word, unsigned off, ap_uint<48> value) {
#pragma HLS INLINE
    for (int i = 0; i < 6; ++i) {
#pragma HLS UNROLL
        stream_set_byte(word, off + i, value.range(47 - i * 8, 40 - i * 8));
    }
}

static ap_uint<16> stream_ipv4_checksum_ihl5(ap_uint<STREAM_WORD_BITS> word, unsigned ip_off) {
#pragma HLS INLINE
    ap_uint<32> sum = 0;
    for (unsigned i = 0; i < 20; i += 2) {
#pragma HLS UNROLL
        if (i != 10) sum += stream_read_be16(word, ip_off + i);
    }
    sum = (sum & 0xffff) + (sum >> 16);
    sum = (sum & 0xffff) + (sum >> 16);
    return ap_uint<16>(~sum);
}

static void route_first_word(packet_axis_t &beat, unsigned &route_hit) {
#pragma HLS INLINE
    ap_uint<STREAM_WORD_BITS> word = beat.data;
    const unsigned ip_off = 14;
    if (stream_read_be16(word, 12) != 0x0800 || (stream_get_byte(word, ip_off) & 0x0f) != 5) {
        return;
    }
    const ap_uint<32> dst_ip = stream_read_be32(word, ip_off + 16);
    bool hit = false;
    if (dst_ip == STREAM_IP_R3) {
        stream_write_be48(word, 0, STREAM_MAC_R3);
        stream_write_be48(word, 6, STREAM_MAC_R2R3);
        hit = true;
    } else if (dst_ip == STREAM_IP_R1) {
        stream_write_be48(word, 0, STREAM_MAC_R1);
        stream_write_be48(word, 6, STREAM_MAC_R2R1);
        hit = true;
    }
    if (hit) {
        const ap_uint<8> ttl = stream_get_byte(word, ip_off + 8);
        if (ttl != 0) stream_set_byte(word, ip_off + 8, ttl - 1);
        stream_write_be16(word, ip_off + 10, 0);
        stream_write_be16(word, ip_off + 10, stream_ipv4_checksum_ihl5(word, ip_off));
        ++route_hit;
    }
    beat.data = word;
}

using model_wide_t = ap_int<128>;

static ap_int<64> model_saturate(model_wide_t value, unsigned bits) {
#pragma HLS INLINE
    const model_wide_t minimum = -(model_wide_t(1) << (bits - 1));
    const model_wide_t maximum = (model_wide_t(1) << (bits - 1)) - 1;
    if (value < minimum) return ap_int<64>(minimum);
    if (value > maximum) return ap_int<64>(maximum);
    return ap_int<64>(value);
}

static ap_int<16> model_requantize(ap_int<64> value, int source_exp, int target_exp) {
#pragma HLS INLINE
    const int shift = target_exp - source_exp;
    model_wide_t result = value;
    if (shift > 0) {
        model_wide_t magnitude = result < 0 ? -result : result;
        const model_wide_t quotient = magnitude >> shift;
        const model_wide_t remainder = magnitude - (quotient << shift);
        const model_wide_t half = model_wide_t(1) << (shift - 1);
        const bool increment = remainder > half || (remainder == half && quotient[0]);
        result = quotient + (increment ? 1 : 0);
        if (value < 0) result = -result;
    } else if (shift < 0) {
        result <<= -shift;
    }
    if (result < -32768) return -32768;
    if (result > 32767) return 32767;
    return ap_int<16>(result);
}

static unsigned model_validate(const ap_uint<32> cfg[MODEL_CONFIG_WORDS],
                               const ap_uint<8> weights[MODEL_MAX_WEIGHTS]) {
    if (cfg[MODEL_MAGIC] != MODEL_CONFIG_MAGIC) return MODEL_STATUS_BAD_MAGIC;
    if (cfg[MODEL_VERSION] != MODEL_CONFIG_VERSION) return MODEL_STATUS_BAD_VERSION;
    const unsigned contexts = cfg[MODEL_CONTEXT_COUNT];
    if (contexts == 0 || contexts > MODEL_MAX_CONTEXTS || cfg[MODEL_INPUT_COUNT] == 0 ||
        cfg[MODEL_INPUT_COUNT] > MODEL_MAX_VALUES || cfg[MODEL_WEIGHT_COUNT] > MODEL_MAX_WEIGHTS ||
        cfg[MODEL_BIAS_COUNT] > MODEL_MAX_BIASES) return MODEL_STATUS_CAPACITY;
    unsigned prior_layer = 0;
    unsigned expected_inputs = cfg[MODEL_INPUT_COUNT];
    unsigned prior_layer_outputs = 0;
    unsigned next_output_begin = 0;
    for (unsigned c = 0; c < contexts; ++c) {
        const unsigned base = MODEL_CONTEXT_BASE + c * MODEL_CONTEXT_WORDS;
        const unsigned layer = cfg[base + CONTEXT_LAYER];
        const unsigned inputs = cfg[base + CONTEXT_INPUTS];
        const unsigned outputs = cfg[base + CONTEXT_OUTPUTS];
        const unsigned layer_outputs = cfg[base + CONTEXT_LAYER_OUTPUTS];
        const unsigned output_begin = cfg[base + CONTEXT_OUTPUT_BEGIN];
        const unsigned weight_offset = cfg[base + CONTEXT_WEIGHT_OFFSET];
        const unsigned bias_offset = cfg[base + CONTEXT_BIAS_OFFSET];
        const unsigned activation = cfg[base + CONTEXT_ACTIVATION];
        const unsigned classification = cfg[base + CONTEXT_CLASSIFICATION];
        const unsigned accumulator_bits = cfg[base + CONTEXT_ACCUMULATOR_BITS];
        if (inputs == 0 || inputs > MODEL_MAX_INPUTS || outputs == 0 || outputs > MODEL_MAX_NEURONS ||
            layer_outputs > MODEL_MAX_VALUES || output_begin + outputs > layer_outputs ||
            weight_offset + inputs * outputs > cfg[MODEL_WEIGHT_COUNT] ||
            bias_offset + outputs > cfg[MODEL_BIAS_COUNT] || activation > 1 || classification > 2 ||
            accumulator_bits < 2 || accumulator_bits > 63 || (c != 0 && layer < prior_layer))
            return MODEL_STATUS_CONTEXT;
        if (c == 0) {
            if (layer != 0 || inputs != expected_inputs || output_begin != 0)
                return MODEL_STATUS_CONTEXT;
        } else if (layer == prior_layer) {
            if (inputs != expected_inputs || layer_outputs != prior_layer_outputs ||
                output_begin != next_output_begin)
                return MODEL_STATUS_CONTEXT;
        } else {
            if (layer != prior_layer + 1 || next_output_begin != prior_layer_outputs ||
                inputs != prior_layer_outputs || output_begin != 0)
                return MODEL_STATUS_CONTEXT;
            expected_inputs = prior_layer_outputs;
        }
        if (classification != MODEL_CLASS_NONE && (c + 1 != contexts || activation != 0))
            return MODEL_STATUS_CONTEXT;
        if (classification == MODEL_CLASS_BINARY_THRESHOLD && outputs != 1)
            return MODEL_STATUS_CONTEXT;
        const int accumulator_scale = ap_int<32>(cfg[base + CONTEXT_ACCUMULATOR_SCALE]);
        const int output_scale = ap_int<32>(cfg[base + CONTEXT_OUTPUT_SCALE]);
        if (output_scale - accumulator_scale < -62 || output_scale - accumulator_scale > 62)
            return MODEL_STATUS_NUMERICAL;
        for (unsigned i = 0; i < inputs; ++i) {
            const int input_scale = ap_int<32>(cfg[MODEL_SCALE_BASE + c * MODEL_MAX_INPUTS + i]);
            for (unsigned o = 0; o < outputs; ++o) {
#pragma HLS PIPELINE II=1
                const ap_uint<8> code = weights[weight_offset + o * inputs + i];
                if (code > 22) return MODEL_STATUS_NUMERICAL;
                if (code != 0) {
                    const int weight_exp = code <= 11 ? int(code) - 9 : int(code) - 20;
                    const int shift = input_scale + weight_exp - accumulator_scale;
                    if (shift < 0 || shift > 62) return MODEL_STATUS_NUMERICAL;
                }
            }
        }
        prior_layer = layer;
        prior_layer_outputs = layer_outputs;
        next_output_begin = output_begin + outputs;
    }
    if (next_output_begin != prior_layer_outputs ||
        cfg[MODEL_CLASSIFICATION] != cfg[MODEL_CONTEXT_BASE + (contexts - 1) * MODEL_CONTEXT_WORDS + CONTEXT_CLASSIFICATION])
        return MODEL_STATUS_CONTEXT;
    return MODEL_STATUS_OK;
}

static ap_uint<16> model_predict_one(
    const ap_int<16> *features, unsigned feature_base,
    const ap_uint<32> cfg[MODEL_CONFIG_WORDS],
    const ap_uint<8> weights[MODEL_MAX_WEIGHTS],
    const ap_int<64> biases[MODEL_MAX_BIASES]) {
    ap_int<64> current[MODEL_MAX_VALUES];
    ap_int<64> next[MODEL_MAX_VALUES];
#pragma HLS BIND_STORAGE variable=current type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=next type=ram_2p impl=bram
    for (unsigned i = 0; i < MODEL_MAX_VALUES; ++i) {
#pragma HLS PIPELINE II=1
        current[i] = i < cfg[MODEL_INPUT_COUNT] ? features[feature_base + i] : 0;
        next[i] = 0;
    }
    const unsigned contexts = cfg[MODEL_CONTEXT_COUNT];
    for (unsigned c = 0; c < MODEL_MAX_CONTEXTS; ++c) {
        if (c >= contexts) break;
        const unsigned base = MODEL_CONTEXT_BASE + c * MODEL_CONTEXT_WORDS;
        const unsigned layer = cfg[base + CONTEXT_LAYER];
        const unsigned inputs = cfg[base + CONTEXT_INPUTS];
        const unsigned outputs = cfg[base + CONTEXT_OUTPUTS];
        const unsigned layer_outputs = cfg[base + CONTEXT_LAYER_OUTPUTS];
        const unsigned output_begin = cfg[base + CONTEXT_OUTPUT_BEGIN];
        const unsigned weight_offset = cfg[base + CONTEXT_WEIGHT_OFFSET];
        const unsigned bias_offset = cfg[base + CONTEXT_BIAS_OFFSET];
        const unsigned activation = cfg[base + CONTEXT_ACTIVATION];
        const unsigned classification = cfg[base + CONTEXT_CLASSIFICATION];
        const int accumulator_scale = ap_int<32>(cfg[base + CONTEXT_ACCUMULATOR_SCALE]);
        const unsigned accumulator_bits = cfg[base + CONTEXT_ACCUMULATOR_BITS];
        const int output_scale = ap_int<32>(cfg[base + CONTEXT_OUTPUT_SCALE]);
        ap_int<64> best = 0;
        ap_uint<16> best_index = 0;
        for (unsigned o = 0; o < MODEL_MAX_NEURONS; ++o) {
            if (o >= outputs) break;
            model_wide_t accumulator = biases[bias_offset + o];
            for (unsigned i = 0; i < MODEL_MAX_INPUTS; ++i) {
#pragma HLS PIPELINE II=1
                if (i >= inputs) break;
                const ap_uint<8> code = weights[weight_offset + o * inputs + i];
                if (code != 0) {
                    const int weight_exp = code <= 11 ? int(code) - 9 : int(code) - 20;
                    const int input_scale = ap_int<32>(cfg[MODEL_SCALE_BASE + c * MODEL_MAX_INPUTS + i]);
                    const unsigned shift = input_scale + weight_exp - accumulator_scale;
                    model_wide_t term = model_wide_t(current[i]) << shift;
                    accumulator += code <= 11 ? term : -term;
                }
            }
            ap_int<64> value = model_saturate(accumulator, accumulator_bits);
            if (classification == MODEL_CLASS_BINARY_THRESHOLD) return value >= 0 ? 1 : 0;
            if (classification == MODEL_CLASS_MULTICLASS_ARGMAX) {
                if (o == 0 || value > best) { best = value; best_index = o; }
            } else {
                if (activation == 1 && value < 0) value = 0;
                next[output_begin + o] = activation == 1
                    ? ap_int<64>(model_requantize(value, accumulator_scale, output_scale)) : value;
            }
        }
        if (classification == MODEL_CLASS_MULTICLASS_ARGMAX) return best_index;
        const bool layer_complete = c + 1 == contexts ||
            cfg[MODEL_CONTEXT_BASE + (c + 1) * MODEL_CONTEXT_WORDS + CONTEXT_LAYER] != layer;
        if (layer_complete) {
            for (unsigned i = 0; i < MODEL_MAX_VALUES; ++i) {
#pragma HLS PIPELINE II=1
                if (i < layer_outputs) current[i] = next[i];
                next[i] = 0;
            }
        }
    }
    return 0;
}
