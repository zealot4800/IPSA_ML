#pragma once

#include <ap_int.h>

static constexpr unsigned int MAX_PACKET_BYTES = 2048;
static constexpr unsigned int MAX_NEURON_CONTEXTS = 64;
static constexpr unsigned int MAX_FEATURES = 64;
static constexpr unsigned int MAX_WEIGHTS = 4096;
static constexpr unsigned int MAX_LAYERS = 16;
static constexpr unsigned int MAX_CLASSES = 16;

static constexpr unsigned int CFG_ACTIVE_NEURONS = 0;
static constexpr unsigned int CFG_ACTIVE_FEATURES = 1;
static constexpr unsigned int CFG_ACTIVATION = 2;
static constexpr unsigned int CFG_BIAS_BASE = 16;
static constexpr unsigned int CFG_WEIGHT_BASE = CFG_BIAS_BASE + MAX_NEURON_CONTEXTS;
static constexpr unsigned int CFG_FEATURE_OFFSET_BASE = CFG_WEIGHT_BASE + MAX_WEIGHTS;
static constexpr unsigned int NEURON_CONFIG_WORDS = CFG_FEATURE_OFFSET_BASE + MAX_FEATURES;

#define MAC_R2R1 0x000000000101ULL
#define MAC_R2R3 0x000000000201ULL
#define MAC_R1 0x000000000150ULL
#define MAC_R3 0x000000000250ULL

#define IP_R1 0x0a000132U
#define IP_R3 0x0a000232U

static ap_uint<16> read_be16(const ap_uint<8> *data, unsigned int off) {
    return (ap_uint<16>(data[off]) << 8) | ap_uint<16>(data[off + 1]);
}

static ap_uint<32> read_be32(const ap_uint<8> *data, unsigned int off) {
    return (ap_uint<32>(data[off]) << 24) |
           (ap_uint<32>(data[off + 1]) << 16) |
           (ap_uint<32>(data[off + 2]) << 8) |
           ap_uint<32>(data[off + 3]);
}

static void write_be16(ap_uint<8> *data, unsigned int off, ap_uint<16> value) {
    data[off] = value.range(15, 8);
    data[off + 1] = value.range(7, 0);
}

static void write_be48(ap_uint<8> *data, unsigned int off, ap_uint<48> value) {
    for (int i = 0; i < 6; ++i) {
#pragma HLS UNROLL
        data[off + i] = value.range(47 - i * 8, 40 - i * 8);
    }
}

static ap_uint<16> ipv4_checksum(ap_uint<8> *data, unsigned int ip_off, unsigned int ihl_bytes) {
    ap_uint<32> sum = 0;
    for (unsigned int i = 0; i < 60; i += 2) {
#pragma HLS PIPELINE II=1
        if (i < ihl_bytes) {
            ap_uint<16> word = read_be16(data, ip_off + i);
            if (i != 10) {
                sum += word;
            }
        }
    }
    while (sum >> 16) {
        sum = (sum & 0xffff) + (sum >> 16);
    }
    return ap_uint<16>(~sum);
}
