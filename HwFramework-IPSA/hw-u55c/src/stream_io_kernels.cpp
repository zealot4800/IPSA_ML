#include "stream_dataplane.hpp"

extern "C" void packet_source(const ap_uint<STREAM_WORD_BITS> *packet_in,
                              hls::stream<packet_axis_t> &packet_out,
                              unsigned int packet_len,
                              unsigned int word_count) {
#pragma HLS INTERFACE m_axi port=packet_in offset=slave bundle=gmem0 max_read_burst_length=64
#pragma HLS INTERFACE axis port=packet_out
#pragma HLS INTERFACE s_axilite port=packet_in bundle=control
#pragma HLS INTERFACE s_axilite port=packet_len bundle=control
#pragma HLS INTERFACE s_axilite port=word_count bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

    for (unsigned int word_idx = 0; word_idx < word_count; ++word_idx) {
#pragma HLS PIPELINE II=1
        packet_axis_t beat;
        beat.data = packet_in[word_idx];
        beat.keep = 0;
        beat.strb = 0;
        beat.last = word_idx + 1 == word_count;

        for (unsigned int byte_idx = 0; byte_idx < STREAM_WORD_BYTES; ++byte_idx) {
#pragma HLS UNROLL
            const unsigned int packet_idx = word_idx * STREAM_WORD_BYTES + byte_idx;
            if (packet_idx < packet_len) {
                beat.keep[byte_idx] = 1;
                beat.strb[byte_idx] = 1;
            }
        }

        packet_out.write(beat);
    }
}

extern "C" void packet_sink(hls::stream<packet_axis_t> &packet_in,
                            ap_uint<STREAM_WORD_BITS> *packet_out,
                            unsigned int word_count) {
#pragma HLS INTERFACE axis port=packet_in
#pragma HLS INTERFACE m_axi port=packet_out offset=slave bundle=gmem0 max_write_burst_length=64
#pragma HLS INTERFACE s_axilite port=packet_out bundle=control
#pragma HLS INTERFACE s_axilite port=word_count bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

    for (unsigned int word_idx = 0; word_idx < word_count; ++word_idx) {
#pragma HLS PIPELINE II=1
        packet_axis_t beat = packet_in.read();
        packet_out[word_idx] = beat.data;
    }
}
