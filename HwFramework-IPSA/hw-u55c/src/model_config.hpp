#pragma once

// Shared synthesized limits and the compiler-adapter binary layout.
static constexpr unsigned MODEL_CONFIG_MAGIC = 0x44504d4cU; // "DPML"
static constexpr unsigned MODEL_CONFIG_VERSION = 3;
static constexpr unsigned MODEL_MAX_CONTEXTS = 12;
static constexpr unsigned MODEL_MAX_INPUTS = 256;
static constexpr unsigned MODEL_MAX_NEURONS = 32;
static constexpr unsigned MODEL_MAX_VALUES = 256;
static constexpr unsigned MODEL_MAX_WEIGHTS = 65536;
static constexpr unsigned MODEL_MAX_BIASES = MODEL_MAX_CONTEXTS * MODEL_MAX_NEURONS;

static constexpr unsigned MODEL_HEADER_WORDS = 9;
static constexpr unsigned MODEL_CONTEXT_WORDS = 14;
static constexpr unsigned MODEL_CONTEXT_BASE = MODEL_HEADER_WORDS;
static constexpr unsigned MODEL_SCALE_BASE =
    MODEL_CONTEXT_BASE + MODEL_MAX_CONTEXTS * MODEL_CONTEXT_WORDS;
static constexpr unsigned MODEL_CONFIG_WORDS =
    MODEL_SCALE_BASE + MODEL_MAX_CONTEXTS * MODEL_MAX_INPUTS;

enum ModelHeaderWord {
    MODEL_MAGIC = 0,
    MODEL_VERSION = 1,
    MODEL_CONTEXT_COUNT = 2,
    MODEL_INPUT_COUNT = 3,
    MODEL_WEIGHT_COUNT = 4,
    MODEL_BIAS_COUNT = 5,
    MODEL_CLASSIFICATION = 6,
    MODEL_NPB_INPUTS = 7,
    MODEL_NPB_NEURONS = 8
};

enum ModelContextWord {
    CONTEXT_LAYER = 0,
    CONTEXT_VALID_INPUTS = 1,
    CONTEXT_VALID_NEURONS = 2,
    CONTEXT_LAYER_OUTPUTS = 3,
    CONTEXT_OUTPUT_BEGIN = 4,
    CONTEXT_WEIGHT_OFFSET = 5,
    CONTEXT_BIAS_OFFSET = 6,
    CONTEXT_ACTIVATION = 7,
    CONTEXT_CLASSIFICATION = 8,
    CONTEXT_ACCUMULATOR_SCALE = 9,
    CONTEXT_ACCUMULATOR_BITS = 10,
    CONTEXT_OUTPUT_SCALE = 11,
    CONTEXT_LAYER_INPUTS = 12,
    CONTEXT_INPUT_BEGIN = 13
};

enum ModelClassification {
    MODEL_CLASS_NONE = 0,
    MODEL_CLASS_BINARY_THRESHOLD = 1,
    MODEL_CLASS_MULTICLASS_ARGMAX = 2
};

enum ModelStatus {
    MODEL_STATUS_OK = 0,
    MODEL_STATUS_BAD_MAGIC = 1,
    MODEL_STATUS_BAD_VERSION = 2,
    MODEL_STATUS_CAPACITY = 3,
    MODEL_STATUS_CONTEXT = 4,
    MODEL_STATUS_NUMERICAL = 5
};
