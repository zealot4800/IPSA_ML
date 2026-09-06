#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/model_config.hpp"
#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"

static constexpr unsigned STREAM_WORD_BYTES = 64;

template <typename T>
static std::vector<T> read_binary(const std::string &path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error("unable to open " + path);
    const std::streamsize bytes = input.tellg();
    if (bytes < 0 || bytes % sizeof(T) != 0) throw std::runtime_error("invalid binary size: " + path);
    input.seekg(0);
    std::vector<T> result(static_cast<size_t>(bytes) / sizeof(T));
    if (bytes != 0 && !input.read(reinterpret_cast<char *>(result.data()), bytes))
        throw std::runtime_error("unable to read " + path);
    return result;
}

static void write_binary(const std::string &path, const std::vector<uint8_t> &bytes) {
    std::ofstream output(path, std::ios::binary);
    if (!output || (!bytes.empty() && !output.write(reinterpret_cast<const char *>(bytes.data()), bytes.size())))
        throw std::runtime_error("unable to write " + path);
}

static std::vector<int16_t> read_vectors(const std::string &path, unsigned input_count,
                                         unsigned &vector_count) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("unable to open " + path);
    std::vector<int16_t> result;
    std::string line;
    unsigned row = 0;
    while (std::getline(input, line)) {
        ++row;
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream values(line);
        std::vector<int16_t> current;
        int value = 0;
        while (values >> value) {
            if (value < -32768 || value > 32767)
                throw std::runtime_error("feature outside signed 16-bit range at row " + std::to_string(row));
            current.push_back(static_cast<int16_t>(value));
        }
        if (current.empty()) continue;
        if (current.size() != input_count)
            throw std::runtime_error("feature count mismatch at row " + std::to_string(row));
        result.insert(result.end(), current.begin(), current.end());
    }
    vector_count = input_count == 0 ? 0 : result.size() / input_count;
    if (vector_count == 0) throw std::runtime_error("no quantized feature vectors supplied");
    return result;
}

static void usage(const char *program) {
    std::cerr << "Usage: " << program
              << " <stream_system.xclbin> --model-dir DIR --vectors FILE"
                 " [--packet FILE --packet-out FILE] [--device N]\n";
}

int main(int argc, char **argv) {
    if (argc < 6) { usage(argv[0]); return 1; }
    try {
        const std::string xclbin_path = argv[1];
        std::string model_dir;
        std::string vector_path;
        std::string packet_path;
        std::string packet_output_path;
        unsigned device_index = 0;
        for (int i = 2; i < argc; ++i) {
            const std::string option = argv[i];
            if (option == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
            else if (option == "--vectors" && i + 1 < argc) vector_path = argv[++i];
            else if (option == "--packet" && i + 1 < argc) packet_path = argv[++i];
            else if (option == "--packet-out" && i + 1 < argc) packet_output_path = argv[++i];
            else if (option == "--device" && i + 1 < argc)
                device_index = static_cast<unsigned>(std::stoul(argv[++i]));
            else { usage(argv[0]); return 1; }
        }
        if (model_dir.empty() || vector_path.empty()) { usage(argv[0]); return 1; }

        auto config = read_binary<uint32_t>(model_dir + "/model_config.bin");
        auto weights = read_binary<uint8_t>(model_dir + "/weight_codes.bin");
        auto biases = read_binary<int64_t>(model_dir + "/biases.bin");
        if (config.size() != MODEL_CONFIG_WORDS || config[MODEL_MAGIC] != MODEL_CONFIG_MAGIC ||
            config[MODEL_VERSION] != MODEL_CONFIG_VERSION)
            throw std::runtime_error("unsupported model configuration header");
        if (weights.size() != config[MODEL_WEIGHT_COUNT] || biases.size() != config[MODEL_BIAS_COUNT] ||
            weights.size() > MODEL_MAX_WEIGHTS || biases.size() > MODEL_MAX_BIASES)
            throw std::runtime_error("model parameter file size does not match configuration");
        unsigned vector_count = 0;
        auto features = read_vectors(vector_path, config[MODEL_INPUT_COUNT], vector_count);
        std::vector<uint16_t> predictions(vector_count, 0);

        std::vector<uint8_t> packet;
        if (!packet_path.empty()) packet = read_binary<uint8_t>(packet_path);
        const unsigned word_count = (packet.size() + STREAM_WORD_BYTES - 1) / STREAM_WORD_BYTES;
        const unsigned transfer_bytes = std::max(1U, word_count) * STREAM_WORD_BYTES;
        std::vector<uint8_t> padded_packet(transfer_bytes, 0);
        std::vector<uint8_t> output(transfer_bytes, 0);
        std::copy(packet.begin(), packet.end(), padded_packet.begin());

        auto device = xrt::device(device_index);
        auto uuid = device.load_xclbin(xclbin_path);
        auto source_kernel = xrt::kernel(device, uuid, "packet_source");
        auto dataplane_kernel = xrt::kernel(device, uuid, "ipsa_stream_dataplane");
        auto sink_kernel = xrt::kernel(device, uuid, "packet_sink");

        auto in_bo = xrt::bo(device, padded_packet.size(), source_kernel.group_id(0));
        auto out_bo = xrt::bo(device, output.size(), sink_kernel.group_id(1));
        auto packet_count_bo = xrt::bo(device, sizeof(uint32_t), dataplane_kernel.group_id(3));
        auto route_hits_bo = xrt::bo(device, sizeof(uint32_t), dataplane_kernel.group_id(4));
        auto last_class_bo = xrt::bo(device, sizeof(uint32_t), dataplane_kernel.group_id(5));
        auto config_bo = xrt::bo(device, config.size() * sizeof(uint32_t), dataplane_kernel.group_id(6));
        auto weights_bo = xrt::bo(device, std::max<size_t>(1, weights.size()), dataplane_kernel.group_id(7));
        auto biases_bo = xrt::bo(device, std::max<size_t>(1, biases.size()) * sizeof(int64_t), dataplane_kernel.group_id(8));
        auto features_bo = xrt::bo(device, features.size() * sizeof(int16_t), dataplane_kernel.group_id(9));
        auto predictions_bo = xrt::bo(device, predictions.size() * sizeof(uint16_t), dataplane_kernel.group_id(10));
        auto status_bo = xrt::bo(device, sizeof(uint32_t), dataplane_kernel.group_id(12));

        std::memcpy(in_bo.map<void *>(), padded_packet.data(), padded_packet.size());
        std::memcpy(config_bo.map<void *>(), config.data(), config.size() * sizeof(uint32_t));
        if (!weights.empty()) std::memcpy(weights_bo.map<void *>(), weights.data(), weights.size());
        if (!biases.empty()) std::memcpy(biases_bo.map<void *>(), biases.data(), biases.size() * sizeof(int64_t));
        std::memcpy(features_bo.map<void *>(), features.data(), features.size() * sizeof(int16_t));
        in_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        config_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        weights_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        biases_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        features_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        auto sink_run = xrt::run(sink_kernel);
        sink_run.set_arg(1, out_bo);
        sink_run.set_arg(2, word_count);
        auto dataplane_run = xrt::run(dataplane_kernel);
        dataplane_run.set_arg(2, word_count);
        dataplane_run.set_arg(3, packet_count_bo);
        dataplane_run.set_arg(4, route_hits_bo);
        dataplane_run.set_arg(5, last_class_bo);
        dataplane_run.set_arg(6, config_bo);
        dataplane_run.set_arg(7, weights_bo);
        dataplane_run.set_arg(8, biases_bo);
        dataplane_run.set_arg(9, features_bo);
        dataplane_run.set_arg(10, predictions_bo);
        dataplane_run.set_arg(11, vector_count);
        dataplane_run.set_arg(12, status_bo);
        auto source_run = xrt::run(source_kernel);
        source_run.set_arg(0, in_bo);
        source_run.set_arg(2, static_cast<unsigned>(packet.size()));
        source_run.set_arg(3, word_count);

        sink_run.start();
        dataplane_run.start();
        source_run.start();
        source_run.wait();
        dataplane_run.wait();
        sink_run.wait();

        uint32_t model_status = 0;
        uint32_t packet_count = 0;
        uint32_t route_hits = 0;
        predictions_bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        status_bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        packet_count_bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        route_hits_bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        std::memcpy(predictions.data(), predictions_bo.map<void *>(), predictions.size() * sizeof(uint16_t));
        std::memcpy(&model_status, status_bo.map<void *>(), sizeof(model_status));
        std::memcpy(&packet_count, packet_count_bo.map<void *>(), sizeof(packet_count));
        std::memcpy(&route_hits, route_hits_bo.map<void *>(), sizeof(route_hits));
        if (model_status != MODEL_STATUS_OK) {
            std::cerr << "FPGA rejected model configuration, status=" << model_status << "\n";
            return 2;
        }
        for (unsigned i = 0; i < vector_count; ++i)
            std::cout << "prediction[" << i << "]=" << predictions[i] << "\n";
        std::cout << "packets=" << packet_count << " route_hits=" << route_hits << "\n";
        if (!packet_output_path.empty()) {
            output.resize(packet.size());
            out_bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            std::memcpy(output.data(), out_bo.map<void *>(), output.size());
            write_binary(packet_output_path, output);
        }
    } catch (const std::exception &error) {
        std::cerr << "stream_host: " << error.what() << "\n";
        return 1;
    }
    return 0;
}
