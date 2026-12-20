#ifndef RECONF_SWITCH_IPSA_NEURON_PRIMITIVE_H
#define RECONF_SWITCH_IPSA_NEURON_PRIMITIVE_H

#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

#include <glog/logging.h>

#include "defs.h"

enum class ActivationFunction {
    NONE = 0,
    RELU = 1,
    SIGMOID = 2,
    SOFTMAX = 3
};

enum class ClassificationFunction {
    NONE = 0,
    BINARY_THRESHOLD = 1,
    MULTICLASS_ARGMAX = 2
};

struct NeuronPrimitiveContext {
    uint16_t context_id = 0;
    uint32_t num_inputs = 0;
    uint32_t num_neurons = 0;
    uint32_t input_bitwidth = 16;
    uint32_t output_bitwidth = 16;
    uint32_t output_shift = 0;
    bool inputs_are_signed = true;
    bool weights_are_signed = true;
    std::vector<int32_t> weights;
    std::vector<int64_t> biases;
    ActivationFunction activation = ActivationFunction::NONE;
    bool power_of_two_weights = false;
    std::vector<int32_t> input_scale_exponents;
    int32_t accumulator_scale_exponent = 0;
    uint32_t accumulator_bitwidth = 40;
    int32_t output_scale_exponent = 0;
    bool nearest_even_rounding = true;
    bool saturating_arithmetic = true;
    ClassificationFunction classification = ClassificationFunction::NONE;
    uint32_t layer_inputs = 0;
    uint32_t input_begin = 0;
    uint32_t layer_outputs = 0;
    uint32_t output_begin = 0;
    uint32_t valid_input_count = 0;
    uint32_t valid_neuron_count = 0;

    bool tiled() const { return layer_inputs != 0; }
    bool fixed_block() const { return valid_input_count != 0 || valid_neuron_count != 0; }
    uint32_t valid_inputs() const { return fixed_block() ? valid_input_count : num_inputs; }
    uint32_t valid_neurons() const { return fixed_block() ? valid_neuron_count : num_neurons; }
    bool completes_neurons() const { return !tiled() || input_begin + valid_inputs() == layer_inputs; }
    bool completes_layer() const { return !tiled() || output_begin + valid_neurons() == layer_outputs; }
    uint32_t expected_biases() const { return fixed_block() || completes_neurons() ? num_neurons : 0; }
};

class NeuronPrimitiveManager {
public:
    static NeuronPrimitiveManager& instance();

    bool upsert_context(const NeuronPrimitiveContext& ctx);
    const NeuronPrimitiveContext* get_context(uint16_t context_id) const;
    bool erase_context(uint16_t context_id);
    void clear();

private:
    NeuronPrimitiveManager() = default;
    NeuronPrimitiveManager(const NeuronPrimitiveManager&) = delete;
    NeuronPrimitiveManager& operator=(const NeuronPrimitiveManager&) = delete;

    mutable std::mutex mutex_;
    std::unordered_map<uint16_t, NeuronPrimitiveContext> contexts_;
};

Data execute_neuron_primitive(const NeuronPrimitiveContext& ctx, const Data& features,
                              NeuronTileState* state = nullptr);

class SigmoidTableManager {
public:
    static SigmoidTableManager& instance();

    bool load_table(int32_t min_input,
                    int32_t max_input,
                    uint32_t value_bitwidth,
                    uint32_t input_multiplier,
                    const std::vector<uint32_t>& values);

    void clear();
    bool is_loaded() const;
    uint32_t lookup(int32_t input) const;
    uint32_t value_bitwidth() const;
    uint32_t input_multiplier() const;

private:
    SigmoidTableManager() = default;
    SigmoidTableManager(const SigmoidTableManager&) = delete;
    SigmoidTableManager& operator=(const SigmoidTableManager&) = delete;

    mutable std::mutex mutex_;
    int32_t min_input_ = 0;
    int32_t max_input_ = -1;
    uint32_t value_bitwidth_ = 0;
    uint32_t input_multiplier_ = 1;
    std::vector<uint32_t> table_;
};

class ExpTableManager {
public:
    static ExpTableManager& instance();

    bool load_table(int32_t min_input,
                    int32_t max_input,
                    uint32_t input_multiplier,
                    uint32_t value_scale,
                    const std::vector<uint32_t>& values);

    void clear();
    bool is_loaded() const;
    uint32_t lookup(int32_t input) const;
    uint32_t value_scale() const;

private:
    ExpTableManager() = default;
    ExpTableManager(const ExpTableManager&) = delete;
    ExpTableManager& operator=(const ExpTableManager&) = delete;

    mutable std::mutex mutex_;
    int32_t min_input_ = 0;
    int32_t max_input_ = -1;
    uint32_t input_multiplier_ = 1;
    uint32_t value_scale_ = 1;
    std::vector<uint32_t> table_;
};

Data apply_sigmoid_lookup(const Data& input, uint32_t desired_bitwidth);


#endif // RECONF_SWITCH_IPSA_NEURON_PRIMITIVE_H
