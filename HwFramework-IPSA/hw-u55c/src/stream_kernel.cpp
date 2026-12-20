#include "stream_dataplane.hpp"

extern "C" void ipsa_stream_dataplane(
    hls::stream<packet_axis_t> &packet_in,
    hls::stream<packet_axis_t> &packet_out,
    unsigned word_count,
    unsigned *packet_count,
    unsigned *route_hits,
    unsigned *last_class,
    const ap_uint<32> *model_config,
    const ap_uint<8> *model_weights,
    const ap_int<64> *model_biases,
    const ap_int<16> *feature_vectors,
    ap_uint<16> *predictions,
    unsigned vector_count,
    unsigned *model_status) {
#pragma HLS INTERFACE axis port=packet_in
#pragma HLS INTERFACE axis port=packet_out
#pragma HLS INTERFACE m_axi port=packet_count offset=slave bundle=gmem0
#pragma HLS INTERFACE m_axi port=route_hits offset=slave bundle=gmem0
#pragma HLS INTERFACE m_axi port=last_class offset=slave bundle=gmem0
#pragma HLS INTERFACE m_axi port=model_config offset=slave bundle=gmem1 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=model_weights offset=slave bundle=gmem2 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=model_biases offset=slave bundle=gmem3 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=feature_vectors offset=slave bundle=gmem4 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=predictions offset=slave bundle=gmem5 max_write_burst_length=64
#pragma HLS INTERFACE m_axi port=model_status offset=slave bundle=gmem0
#pragma HLS INTERFACE s_axilite port=word_count bundle=control
#pragma HLS INTERFACE s_axilite port=packet_count bundle=control
#pragma HLS INTERFACE s_axilite port=route_hits bundle=control
#pragma HLS INTERFACE s_axilite port=last_class bundle=control
#pragma HLS INTERFACE s_axilite port=model_config bundle=control
#pragma HLS INTERFACE s_axilite port=model_weights bundle=control
#pragma HLS INTERFACE s_axilite port=model_biases bundle=control
#pragma HLS INTERFACE s_axilite port=feature_vectors bundle=control
#pragma HLS INTERFACE s_axilite port=predictions bundle=control
#pragma HLS INTERFACE s_axilite port=vector_count bundle=control
#pragma HLS INTERFACE s_axilite port=model_status bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

    bool start_of_packet = true;
    unsigned packets = 0;
    unsigned hits = 0;
    for (unsigned i = 0; i < word_count; ++i) {
#pragma HLS PIPELINE II=1
        packet_axis_t beat = packet_in.read();
        if (start_of_packet) {
            route_first_word(beat, hits);
            start_of_packet = false;
        }
        if (beat.last) {
            ++packets;
            start_of_packet = true;
        }
        packet_out.write(beat);
    }

    ap_uint<32> config[MODEL_CONFIG_WORDS];
    ap_uint<8> weights[MODEL_MAX_WEIGHTS];
    ap_int<64> biases[MODEL_MAX_BIASES];
#pragma HLS BIND_STORAGE variable=config type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=weights type=ram_2p impl=uram
#pragma HLS BIND_STORAGE variable=biases type=ram_2p impl=bram
    for (unsigned i = 0; i < MODEL_CONFIG_WORDS; ++i) {
#pragma HLS PIPELINE II=1
        config[i] = model_config[i];
    }
    unsigned weight_count = config[MODEL_WEIGHT_COUNT];
    if (weight_count > MODEL_MAX_WEIGHTS) weight_count = MODEL_MAX_WEIGHTS;
    for (unsigned i = 0; i < MODEL_MAX_WEIGHTS; ++i) {
#pragma HLS PIPELINE II=1
        weights[i] = i < weight_count ? model_weights[i] : ap_uint<8>(0);
    }
    unsigned bias_count = config[MODEL_BIAS_COUNT];
    if (bias_count > MODEL_MAX_BIASES) bias_count = MODEL_MAX_BIASES;
    for (unsigned i = 0; i < MODEL_MAX_BIASES; ++i) {
#pragma HLS PIPELINE II=1
        biases[i] = i < bias_count ? model_biases[i] : ap_int<64>(0);
    }

    const unsigned status = model_validate(config, weights, biases);
    unsigned final_prediction = 0;
    if (status == MODEL_STATUS_OK) {
        const unsigned input_count = config[MODEL_INPUT_COUNT];
        for (unsigned vector = 0; vector < vector_count; ++vector) {
            const ap_uint<16> prediction = model_predict_one(
                feature_vectors, vector * input_count, config, weights, biases);
            predictions[vector] = prediction;
            final_prediction = prediction;
        }
    }
    packet_count[0] = packets;
    route_hits[0] = hits;
    last_class[0] = final_prediction;
    model_status[0] = status;
}
