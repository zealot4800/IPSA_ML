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
        model_wide_t magnitude = result;
        if (result < 0) magnitude = model_wide_t(-result);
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
                               const ap_uint<8> weights[MODEL_MAX_WEIGHTS],
                               const ap_int<64> biases[MODEL_MAX_BIASES]) {
    if (cfg[MODEL_MAGIC] != MODEL_CONFIG_MAGIC) return MODEL_STATUS_BAD_MAGIC;
    if (cfg[MODEL_VERSION] != MODEL_CONFIG_VERSION) return MODEL_STATUS_BAD_VERSION;
    const unsigned contexts = cfg[MODEL_CONTEXT_COUNT];
    const unsigned block_inputs = cfg[MODEL_NPB_INPUTS];
    const unsigned block_outputs = cfg[MODEL_NPB_NEURONS];
    if (contexts == 0 || contexts > MODEL_MAX_CONTEXTS || cfg[MODEL_INPUT_COUNT] == 0 ||
        cfg[MODEL_INPUT_COUNT] > MODEL_MAX_VALUES || block_inputs == 0 || block_inputs > MODEL_MAX_INPUTS ||
        block_outputs == 0 || block_outputs > MODEL_MAX_NEURONS) return MODEL_STATUS_CAPACITY;
    const unsigned block_weight_count = block_inputs * block_outputs;
    const unsigned weight_count = contexts * block_weight_count;
    const unsigned bias_count = contexts * block_outputs;
    if (weight_count > MODEL_MAX_WEIGHTS || cfg[MODEL_WEIGHT_COUNT] != weight_count ||
        bias_count > MODEL_MAX_BIASES || cfg[MODEL_BIAS_COUNT] != bias_count) return MODEL_STATUS_CAPACITY;
    int prior_layer = -1;
    unsigned layer_inputs = cfg[MODEL_INPUT_COUNT];
    unsigned layer_outputs = 0;
    unsigned layer_classification = MODEL_CLASS_NONE;
    unsigned layer_context = MODEL_CONTEXT_BASE;
    unsigned next_input = 0;
    unsigned next_output = 0;
    unsigned group_outputs = 0;
    ap_uint<64> partial_bound[MODEL_MAX_NEURONS];
    for (unsigned c = 0; c < contexts; ++c) {
        const unsigned base = MODEL_CONTEXT_BASE + c * MODEL_CONTEXT_WORDS;
        const int layer = cfg[base + CONTEXT_LAYER];
        const unsigned inputs = cfg[base + CONTEXT_VALID_INPUTS];
        const unsigned outputs = cfg[base + CONTEXT_VALID_NEURONS];
        const unsigned input_begin = cfg[base + CONTEXT_INPUT_BEGIN];
        const unsigned output_begin = cfg[base + CONTEXT_OUTPUT_BEGIN];
        const unsigned weight_offset = cfg[base + CONTEXT_WEIGHT_OFFSET];
        const unsigned bias_offset = cfg[base + CONTEXT_BIAS_OFFSET];
        const unsigned activation = cfg[base + CONTEXT_ACTIVATION];
        const unsigned classification = cfg[base + CONTEXT_CLASSIFICATION];
        const unsigned accumulator_bits = cfg[base + CONTEXT_ACCUMULATOR_BITS];
        if (layer != prior_layer) {
            if (layer != prior_layer + 1 || next_input != 0 || next_output != layer_outputs ||
                layer_classification != MODEL_CLASS_NONE)
                return MODEL_STATUS_CONTEXT;
            if (c != 0) layer_inputs = layer_outputs;
            layer_outputs = cfg[base + CONTEXT_LAYER_OUTPUTS];
            layer_classification = classification;
            layer_context = base;
            next_output = 0;
        }
        if (inputs == 0 || inputs > block_inputs || outputs == 0 || outputs > block_outputs ||
            layer_outputs == 0 || layer_outputs > MODEL_MAX_VALUES || accumulator_bits < 2 || accumulator_bits > 63 ||
            cfg[base + CONTEXT_LAYER_INPUTS] != layer_inputs || cfg[base + CONTEXT_LAYER_OUTPUTS] != layer_outputs ||
            input_begin != next_input || output_begin != next_output ||
            input_begin + inputs > layer_inputs || output_begin + outputs > layer_outputs ||
            activation > 1 || classification > MODEL_CLASS_MULTICLASS_ARGMAX || classification != layer_classification)
            return MODEL_STATUS_CONTEXT;
        const bool complete = input_begin + inputs == layer_inputs;
        if (input_begin == 0) group_outputs = outputs;
        if (group_outputs != outputs || weight_offset != c * block_weight_count ||
            bias_offset != c * block_outputs ||
            (classification != MODEL_CLASS_NONE && activation != 0) ||
            (classification == MODEL_CLASS_BINARY_THRESHOLD && layer_outputs != 1))
            return MODEL_STATUS_CONTEXT;
        const int accumulator_scale = ap_int<32>(cfg[base + CONTEXT_ACCUMULATOR_SCALE]);
        const int output_scale = ap_int<32>(cfg[base + CONTEXT_OUTPUT_SCALE]);
        if (cfg[base + CONTEXT_ACCUMULATOR_SCALE] != cfg[layer_context + CONTEXT_ACCUMULATOR_SCALE] ||
            cfg[base + CONTEXT_OUTPUT_SCALE] != cfg[layer_context + CONTEXT_OUTPUT_SCALE] ||
            accumulator_bits != cfg[layer_context + CONTEXT_ACCUMULATOR_BITS] ||
            activation != cfg[layer_context + CONTEXT_ACTIVATION] ||
            ap_int<33>(output_scale) - accumulator_scale < -62 ||
            ap_int<33>(output_scale) - accumulator_scale > 62)
            return MODEL_STATUS_NUMERICAL;
        for (unsigned i = inputs; i < block_inputs; ++i) {
            if (cfg[MODEL_SCALE_BASE + c * MODEL_MAX_INPUTS + i] != 0) return MODEL_STATUS_NUMERICAL;
        }
        for (unsigned o = 0; o < block_outputs; ++o) {
            if ((!complete || o >= outputs) && biases[bias_offset + o] != 0) return MODEL_STATUS_NUMERICAL;
            if (input_begin == 0) partial_bound[o] = 0;
            for (unsigned i = 0; i < block_inputs; ++i) {
#pragma HLS PIPELINE II=1
                const ap_uint<8> code = weights[weight_offset + o * block_inputs + i];
                if (code > 22) return MODEL_STATUS_NUMERICAL;
                if (code != 0) {
                    if (i >= inputs || o >= outputs) return MODEL_STATUS_NUMERICAL;
                    const int exponent = code <= 11 ? int(code) - 9 : int(code) - 20;
                    const int scale = ap_int<32>(cfg[MODEL_SCALE_BASE + c * MODEL_MAX_INPUTS + i]);
                    const ap_int<34> shift = ap_int<34>(scale) + exponent - accumulator_scale;
                    if (shift < 0 || shift > 62) return MODEL_STATUS_NUMERICAL;
                    if (!complete) {
                        if (shift >= 48) return MODEL_STATUS_NUMERICAL;
                        const ap_uint<64> term_bound = ap_uint<64>(32768) << unsigned(shift);
                        const ap_uint<64> limit = (ap_uint<64>(1) << 63) - 1;
                        if (partial_bound[o] > limit - term_bound) return MODEL_STATUS_NUMERICAL;
                        partial_bound[o] += term_bound;
                    }
                }
            }
        }
        prior_layer = layer;
        next_input = complete ? 0 : input_begin + inputs;
        if (complete) next_output += outputs;
    }
    if (next_input != 0 || next_output != layer_outputs || layer_classification == MODEL_CLASS_NONE ||
        cfg[MODEL_CLASSIFICATION] != layer_classification)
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
        if (i < cfg[MODEL_INPUT_COUNT]) {
            current[i] = ap_int<64>(features[feature_base + i]);
        } else {
            current[i] = ap_int<64>(0);
        }
        next[i] = 0;
    }
    const unsigned contexts = cfg[MODEL_CONTEXT_COUNT];
    const unsigned block_inputs = cfg[MODEL_NPB_INPUTS];
    const unsigned block_outputs = cfg[MODEL_NPB_NEURONS];
    ap_int<64> partial[MODEL_MAX_NEURONS];
    ap_int<64> best = 0;
    ap_uint<16> best_index = 0;
    for (unsigned c = 0; c < MODEL_MAX_CONTEXTS; ++c) {
        if (c >= contexts) break;
        const unsigned base = MODEL_CONTEXT_BASE + c * MODEL_CONTEXT_WORDS;
        const unsigned inputs = cfg[base + CONTEXT_VALID_INPUTS];
        const unsigned outputs = cfg[base + CONTEXT_VALID_NEURONS];
        const unsigned input_begin = cfg[base + CONTEXT_INPUT_BEGIN];
        const unsigned output_begin = cfg[base + CONTEXT_OUTPUT_BEGIN];
        const unsigned layer_inputs = cfg[base + CONTEXT_LAYER_INPUTS];
        const unsigned layer_outputs = cfg[base + CONTEXT_LAYER_OUTPUTS];
        const unsigned weight_offset = cfg[base + CONTEXT_WEIGHT_OFFSET];
        const unsigned bias_offset = cfg[base + CONTEXT_BIAS_OFFSET];
        const unsigned activation = cfg[base + CONTEXT_ACTIVATION];
        const unsigned classification = cfg[base + CONTEXT_CLASSIFICATION];
        const int accumulator_scale = ap_int<32>(cfg[base + CONTEXT_ACCUMULATOR_SCALE]);
        const unsigned accumulator_bits = cfg[base + CONTEXT_ACCUMULATOR_BITS];
        const int output_scale = ap_int<32>(cfg[base + CONTEXT_OUTPUT_SCALE]);
        const bool complete = input_begin + inputs == layer_inputs;
        for (unsigned o = 0; o < block_outputs; ++o) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=MODEL_MAX_NEURONS
            model_wide_t accumulator = 0;
            if (input_begin != 0 && o < outputs) accumulator = partial[o];
            for (unsigned i = 0; i < block_inputs; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=MODEL_MAX_INPUTS
#pragma HLS PIPELINE II=1
                const ap_uint<8> code = weights[weight_offset + o * block_inputs + i];
                if (code != 0) {
                    const int weight_exp = code <= 11 ? int(code) - 9 : int(code) - 20;
                    const int input_scale = ap_int<32>(cfg[MODEL_SCALE_BASE + c * MODEL_MAX_INPUTS + i]);
                    const unsigned shift = unsigned(ap_int<34>(input_scale) + weight_exp - accumulator_scale);
                    const model_wide_t term = model_wide_t(current[input_begin + i]) << shift;
                    if (code <= 11) {
                        accumulator += term;
                    } else {
                        accumulator -= term;
                    }
                }
            }
            if (o >= outputs) continue;
            if (!complete) {
                partial[o] = ap_int<64>(accumulator);
                continue;
            }
            accumulator += biases[bias_offset + o];
            ap_int<64> value = model_saturate(accumulator, accumulator_bits);
            const unsigned index = output_begin + o;
            if (classification == MODEL_CLASS_BINARY_THRESHOLD) {
                best_index = value >= 0 ? 1 : 0;
            } else if (classification == MODEL_CLASS_MULTICLASS_ARGMAX) {
                if (index == 0 || value > best) {
                    best = value;
                    best_index = index;
                }
            } else {
                if (activation == 1 && value < 0) value = 0;
                next[index] = activation == 1
                    ? ap_int<64>(model_requantize(value, accumulator_scale, output_scale)) : value;
            }
        }
        if (!complete || output_begin + outputs != layer_outputs) continue;
        if (classification != MODEL_CLASS_NONE) return best_index;
        for (unsigned i = 0; i < MODEL_MAX_VALUES; ++i) {
#pragma HLS PIPELINE II=1
            if (i < layer_outputs) current[i] = next[i];
        }
    }
    return 0;
}
