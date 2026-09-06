#include "dataplane.hpp"

extern "C" void ipsa_dataplane(const ap_uint<8> *packet_in,
                               ap_uint<8> *packet_out,
                               unsigned int packet_len,
                               const int *neuron_config,
                               int *neuron_scores,
                               unsigned int *route_hit,
                               unsigned int *class_score,
                               unsigned int *best_neuron) {
#pragma HLS INTERFACE m_axi port=packet_in offset=slave bundle=gmem0 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=packet_out offset=slave bundle=gmem1 max_write_burst_length=64
#pragma HLS INTERFACE m_axi port=neuron_config offset=slave bundle=gmem2 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=neuron_scores offset=slave bundle=gmem3 max_write_burst_length=64
#pragma HLS INTERFACE m_axi port=route_hit offset=slave bundle=gmem4
#pragma HLS INTERFACE m_axi port=class_score offset=slave bundle=gmem4
#pragma HLS INTERFACE m_axi port=best_neuron offset=slave bundle=gmem4
#pragma HLS INTERFACE s_axilite port=packet_in bundle=control
#pragma HLS INTERFACE s_axilite port=packet_out bundle=control
#pragma HLS INTERFACE s_axilite port=packet_len bundle=control
#pragma HLS INTERFACE s_axilite port=neuron_config bundle=control
#pragma HLS INTERFACE s_axilite port=neuron_scores bundle=control
#pragma HLS INTERFACE s_axilite port=route_hit bundle=control
#pragma HLS INTERFACE s_axilite port=class_score bundle=control
#pragma HLS INTERFACE s_axilite port=best_neuron bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

    ap_uint<8> local[MAX_PACKET_BYTES];
#pragma HLS BIND_STORAGE variable=local type=ram_1p impl=bram
    int features[MAX_FEATURES];
#pragma HLS ARRAY_PARTITION variable=features cyclic factor=16

    unsigned int bounded_len = packet_len > MAX_PACKET_BYTES ? MAX_PACKET_BYTES : packet_len;
    for (unsigned int i = 0; i < MAX_PACKET_BYTES; ++i) {
#pragma HLS PIPELINE II=1
        if (i < bounded_len) {
            local[i] = packet_in[i];
        }
    }

    unsigned int hit = 0;
    unsigned int active_neurons = neuron_config[CFG_ACTIVE_NEURONS];
    unsigned int active_features = neuron_config[CFG_ACTIVE_FEATURES];
    int activation = neuron_config[CFG_ACTIVATION];
    if (active_neurons > MAX_NEURON_CONTEXTS) {
        active_neurons = MAX_NEURON_CONTEXTS;
    }
    if (active_features > MAX_FEATURES) {
        active_features = MAX_FEATURES;
    }
    if (active_neurons == 0) {
        active_neurons = 1;
    }

    for (unsigned int i = 0; i < MAX_FEATURES; ++i) {
#pragma HLS PIPELINE II=1
        features[i] = 0;
    }

    int best_score = 0;
    unsigned int best_idx = 0;

    if (bounded_len >= 34 && read_be16(local, 12) == 0x0800) {
        unsigned int ip_off = 14;
        ap_uint<4> ihl_words = local[ip_off] & 0x0f;
        unsigned int ihl_bytes = ihl_words * 4;
        ap_uint<32> dst_ip = read_be32(local, ip_off + 16);

        if (dst_ip == IP_R3) {
            write_be48(local, 0, MAC_R3);
            write_be48(local, 6, MAC_R2R3);
            hit = 1;
        } else if (dst_ip == IP_R1) {
            write_be48(local, 0, MAC_R1);
            write_be48(local, 6, MAC_R2R1);
            hit = 1;
        }

        if (hit != 0 && ihl_bytes >= 20 && bounded_len >= ip_off + ihl_bytes) {
            local[ip_off + 8] = local[ip_off + 8] - 1;
            write_be16(local, ip_off + 10, 0);
            write_be16(local, ip_off + 10, ipv4_checksum(local, ip_off, ihl_bytes));
        }

        for (unsigned int i = 0; i < MAX_FEATURES; ++i) {
#pragma HLS PIPELINE II=1
            if (i < active_features) {
                unsigned int rel_off = neuron_config[CFG_FEATURE_OFFSET_BASE + i];
                unsigned int off = ip_off + rel_off;
                if (off < bounded_len) {
                    features[i] = static_cast<int>(local[off]);
                }
            }
        }

        for (unsigned int n = 0; n < MAX_NEURON_CONTEXTS; ++n) {
            int score = 0;
            if (n < active_neurons) {
                score = neuron_config[CFG_BIAS_BASE + n];
                for (unsigned int f = 0; f < MAX_FEATURES; ++f) {
#pragma HLS PIPELINE II=1
                    if (f < active_features) {
                        unsigned int weight_idx = n * MAX_FEATURES + f;
                        int weight = neuron_config[CFG_WEIGHT_BASE + weight_idx];
                        score += features[f] * weight;
                    }
                }
                if (activation == 1 && score < 0) {
                    score = 0;
                }
            }
            neuron_scores[n] = score;
            if (n == 0 || (n < active_neurons && score > best_score)) {
                best_score = score;
                best_idx = n;
            }
        }
    }

    for (unsigned int i = 0; i < MAX_PACKET_BYTES; ++i) {
#pragma HLS PIPELINE II=1
        if (i < bounded_len) {
            packet_out[i] = local[i];
        }
    }

    route_hit[0] = hit;
    class_score[0] = static_cast<unsigned int>(best_score);
    best_neuron[0] = best_idx;
}
