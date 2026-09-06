#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"

static constexpr unsigned int MAX_FEATURES = 64;
static constexpr unsigned int MAX_NEURON_CONTEXTS = 64;
static constexpr unsigned int MAX_WEIGHTS = 4096;
static constexpr unsigned int CFG_ACTIVE_NEURONS = 0;
static constexpr unsigned int CFG_ACTIVE_FEATURES = 1;
static constexpr unsigned int CFG_ACTIVATION = 2;
static constexpr unsigned int CFG_BIAS_BASE = 16;
static constexpr unsigned int CFG_WEIGHT_BASE = CFG_BIAS_BASE + MAX_NEURON_CONTEXTS;
static constexpr unsigned int CFG_FEATURE_OFFSET_BASE = CFG_WEIGHT_BASE + MAX_WEIGHTS;
static constexpr unsigned int NEURON_CONFIG_WORDS = CFG_FEATURE_OFFSET_BASE + MAX_FEATURES;

static std::vector<uint8_t> make_ping_like_packet() {
    std::vector<uint8_t> packet(98, 0);
    const uint8_t dst_mac[] = {0x00, 0x00, 0x00, 0x00, 0x01, 0x01};
    const uint8_t src_mac[] = {0x00, 0x00, 0x00, 0x00, 0x01, 0x50};
    std::copy(dst_mac, dst_mac + 6, packet.begin());
    std::copy(src_mac, src_mac + 6, packet.begin() + 6);
    packet[12] = 0x08;
    packet[13] = 0x00;
    packet[14] = 0x45;
    packet[16] = 0x00;
    packet[17] = 0x54;
    packet[22] = 64;
    packet[23] = 1;
    packet[26] = 10;
    packet[27] = 0;
    packet[28] = 1;
    packet[29] = 50;
    packet[30] = 10;
    packet[31] = 0;
    packet[32] = 2;
    packet[33] = 50;
    return packet;
}

static void print_usage(const char *prog) {
    std::cerr << "Usage: " << prog
              << " <xclbin> [--device N] [--neurons N] [--features N]"
              << " [--weight W] [--weight-step W] [--bias B] [--bias-step B] [--relu]\n";
}

int main(int argc, char **argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    const std::string xclbin_path = argv[1];
    unsigned int device_index = 0;
    unsigned int active_neurons = 4;
    unsigned int active_features = 16;
    int32_t weight = 1;
    int32_t weight_step = 0;
    int32_t bias = 0;
    int32_t bias_step = 0;
    int32_t activation = 0;

    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            device_index = static_cast<unsigned int>(std::strtoul(argv[++i], nullptr, 0));
        } else if (std::strcmp(argv[i], "--neurons") == 0 && i + 1 < argc) {
            active_neurons = static_cast<unsigned int>(std::strtoul(argv[++i], nullptr, 0));
        } else if (std::strcmp(argv[i], "--features") == 0 && i + 1 < argc) {
            active_features = static_cast<unsigned int>(std::strtoul(argv[++i], nullptr, 0));
        } else if (std::strcmp(argv[i], "--weight") == 0 && i + 1 < argc) {
            weight = static_cast<int32_t>(std::strtol(argv[++i], nullptr, 0));
        } else if (std::strcmp(argv[i], "--weight-step") == 0 && i + 1 < argc) {
            weight_step = static_cast<int32_t>(std::strtol(argv[++i], nullptr, 0));
        } else if (std::strcmp(argv[i], "--bias") == 0 && i + 1 < argc) {
            bias = static_cast<int32_t>(std::strtol(argv[++i], nullptr, 0));
        } else if (std::strcmp(argv[i], "--bias-step") == 0 && i + 1 < argc) {
            bias_step = static_cast<int32_t>(std::strtol(argv[++i], nullptr, 0));
        } else if (std::strcmp(argv[i], "--relu") == 0) {
            activation = 1;
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }
    if (active_features > MAX_FEATURES) {
        active_features = MAX_FEATURES;
    }
    if (active_neurons > MAX_NEURON_CONTEXTS) {
        active_neurons = MAX_NEURON_CONTEXTS;
    }
    if (active_neurons == 0) {
        active_neurons = 1;
    }

    auto device = xrt::device(device_index);
    auto uuid = device.load_xclbin(xclbin_path);
    auto kernel = xrt::kernel(device, uuid, "ipsa_dataplane");

    auto input = make_ping_like_packet();
    std::vector<uint8_t> output(input.size(), 0);
    std::vector<int32_t> neuron_config(NEURON_CONFIG_WORDS, 0);
    std::vector<int32_t> neuron_scores(MAX_NEURON_CONTEXTS, 0);
    neuron_config[CFG_ACTIVE_NEURONS] = static_cast<int32_t>(active_neurons);
    neuron_config[CFG_ACTIVE_FEATURES] = static_cast<int32_t>(active_features);
    neuron_config[CFG_ACTIVATION] = activation;
    for (unsigned int n = 0; n < MAX_NEURON_CONTEXTS; ++n) {
        neuron_config[CFG_BIAS_BASE + n] = bias + static_cast<int32_t>(n) * bias_step;
        for (unsigned int f = 0; f < MAX_FEATURES; ++f) {
            unsigned int weight_idx = n * MAX_FEATURES + f;
            neuron_config[CFG_WEIGHT_BASE + weight_idx] = weight + static_cast<int32_t>(n) * weight_step;
        }
    }
    for (unsigned int f = 0; f < MAX_FEATURES; ++f) {
        neuron_config[CFG_FEATURE_OFFSET_BASE + f] = 12 + (f % 8);
    }

    auto in_bo = xrt::bo(device, input.size(), kernel.group_id(0));
    auto out_bo = xrt::bo(device, output.size(), kernel.group_id(1));
    auto config_bo = xrt::bo(device, neuron_config.size() * sizeof(neuron_config[0]), kernel.group_id(3));
    auto scores_bo = xrt::bo(device, neuron_scores.size() * sizeof(neuron_scores[0]), kernel.group_id(4));
    auto route_bo = xrt::bo(device, sizeof(uint32_t), kernel.group_id(5));
    auto score_bo = xrt::bo(device, sizeof(uint32_t), kernel.group_id(6));
    auto best_bo = xrt::bo(device, sizeof(uint32_t), kernel.group_id(7));

    std::memcpy(in_bo.map<void *>(), input.data(), input.size());
    std::memcpy(config_bo.map<void *>(), neuron_config.data(), neuron_config.size() * sizeof(neuron_config[0]));
    in_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    config_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    auto run = kernel(in_bo,
                      out_bo,
                      static_cast<unsigned int>(input.size()),
                      config_bo,
                      scores_bo,
                      route_bo,
                      score_bo,
                      best_bo);
    run.wait();

    out_bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    scores_bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    route_bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    score_bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    best_bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

    std::memcpy(output.data(), out_bo.map<void *>(), output.size());
    std::memcpy(neuron_scores.data(), scores_bo.map<void *>(), neuron_scores.size() * sizeof(neuron_scores[0]));
    uint32_t route_hit = 0;
    uint32_t class_score = 0;
    uint32_t best_neuron = 0;
    std::memcpy(&route_hit, route_bo.map<void *>(), sizeof(route_hit));
    std::memcpy(&class_score, score_bo.map<void *>(), sizeof(class_score));
    std::memcpy(&best_neuron, best_bo.map<void *>(), sizeof(best_neuron));

    std::cout << "active_neurons=" << active_neurons << "\n";
    std::cout << "active_features=" << active_features << "\n";
    std::cout << "weight=" << weight << "\n";
    std::cout << "weight_step=" << weight_step << "\n";
    std::cout << "bias=" << bias << "\n";
    std::cout << "bias_step=" << bias_step << "\n";
    std::cout << "route_hit=" << route_hit << "\n";
    std::cout << "best_neuron=" << best_neuron << "\n";
    std::cout << "class_score=" << class_score << "\n";
    std::cout << "neuron_scores=";
    for (unsigned int i = 0; i < active_neurons; ++i) {
        std::cout << neuron_scores[i] << (i + 1 == active_neurons ? "\n" : ",");
    }
    std::cout << "dst_mac=";
    for (int i = 0; i < 6; ++i) {
        std::cout << std::hex << static_cast<int>(output[i]) << (i == 5 ? "\n" : ":");
    }

    return route_hit == 1 ? 0 : 2;
}
