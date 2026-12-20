#include "../../rP4-compiler/json.hpp"

#include <zlib.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <tuple>
#include <utility>
#include <vector>

using json = nlohmann::json;

namespace {

struct Target {
    int processor_count;
    std::vector<int> model_processors;
    std::set<int> forwarding_processors;
    int max_inputs;
    int max_neurons;
    int max_values;
    size_t max_parameter_bytes;
    size_t forwarding_parameter_bytes;
    int metadata_bytes;
    int forwarding_metadata_bytes;
    int input_bitwidth;
    int max_accumulator_bitwidth;
    int input_header_id;
    int hidden_header_id;
    int prediction_header_id;
};

struct NpyArray {
    std::string dtype;
    std::vector<size_t> shape;
    std::vector<uint8_t> bytes;
};

struct Layer {
    int index;
    int inputs;
    int outputs;
    std::string activation;
    std::vector<uint8_t> weights;
    std::vector<int64_t> biases;
    std::vector<int32_t> input_scales;
    int32_t accumulator_scale;
    uint32_t accumulator_bits;
    int32_t output_scale;
    bool partials_fit_scratch;
};

struct Placement {
    int processor;
    int context;
    int layer;
    int input_begin;
    int input_count;
    int output_begin;
    int output_count;
    int input_header;
    int input_offset_bits;
    int output_header;
    int output_offset_bits;
    bool classify;
};

uint16_t read16(const std::vector<uint8_t>& data, size_t at) {
    if (at + 2 > data.size()) throw std::runtime_error("truncated binary input");
    return static_cast<uint16_t>(data[at] | (uint16_t(data[at + 1]) << 8));
}

uint32_t read32(const std::vector<uint8_t>& data, size_t at) {
    if (at + 4 > data.size()) throw std::runtime_error("truncated binary input");
    return uint32_t(data[at]) | (uint32_t(data[at + 1]) << 8) |
           (uint32_t(data[at + 2]) << 16) | (uint32_t(data[at + 3]) << 24);
}

std::vector<uint8_t> read_binary(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("unable to open " + path);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(stream)), {});
}

json read_json(const std::string& path) {
    std::ifstream stream(path);
    if (!stream) throw std::runtime_error("unable to open " + path);
    json value;
    stream >> value;
    return value;
}

std::string join(const std::string& root, const std::string& name) {
    if (root.empty() || root == ".") return root.empty() ? name : root + "/" + name;
    return root.back() == '/' ? root + name : root + "/" + name;
}

void ensure_directory(const std::string& path) {
    struct stat info {};
    if (stat(path.c_str(), &info) == 0) {
        if (!S_ISDIR(info.st_mode)) throw std::runtime_error(path + " is not a directory");
        return;
    }
    if (mkdir(path.c_str(), 0755) != 0) throw std::runtime_error("unable to create " + path);
}

std::vector<uint8_t> inflate_raw(const uint8_t* source, size_t compressed, size_t expected) {
    std::vector<uint8_t> result(expected);
    z_stream state {};
    state.next_in = const_cast<Bytef*>(source);
    state.avail_in = static_cast<uInt>(compressed);
    state.next_out = result.data();
    state.avail_out = static_cast<uInt>(result.size());
    if (inflateInit2(&state, -MAX_WBITS) != Z_OK) throw std::runtime_error("cannot initialize ZIP inflater");
    const int rc = inflate(&state, Z_FINISH);
    inflateEnd(&state);
    if (rc != Z_STREAM_END || state.total_out != expected) throw std::runtime_error("invalid compressed NPZ member");
    return result;
}

NpyArray parse_npy(const std::vector<uint8_t>& data, const std::string& name) {
    if (data.size() < 10 || std::memcmp(data.data(), "\x93NUMPY", 6) != 0)
        throw std::runtime_error("invalid NPY member " + name);
    const uint8_t major = data[6];
    size_t header_size = 0;
    size_t header_start = 0;
    if (major == 1) {
        header_size = read16(data, 8);
        header_start = 10;
    } else if (major == 2 || major == 3) {
        header_size = read32(data, 8);
        header_start = 12;
    } else {
        throw std::runtime_error("unsupported NPY version in " + name);
    }
    if (header_start + header_size > data.size()) throw std::runtime_error("truncated NPY header " + name);
    const std::string header(reinterpret_cast<const char*>(data.data() + header_start), header_size);
    if (header.find("'fortran_order': False") == std::string::npos)
        throw std::runtime_error("Fortran-order arrays are unsupported: " + name);
    std::string dtype;
    for (const auto& candidate : {std::string("|u1"), std::string("<u1"), std::string("<i8"), std::string("|i8")}) {
        if (header.find("'descr': '" + candidate + "'") != std::string::npos) dtype = candidate;
    }
    if (dtype.empty()) throw std::runtime_error("unsupported dtype in " + name);
    const size_t shape_key = header.find("'shape':");
    const size_t left = header.find('(', shape_key);
    const size_t right = header.find(')', left);
    if (shape_key == std::string::npos || left == std::string::npos || right == std::string::npos)
        throw std::runtime_error("missing NPY shape in " + name);
    std::vector<size_t> shape;
    std::stringstream shape_stream(header.substr(left + 1, right - left - 1));
    std::string token;
    while (std::getline(shape_stream, token, ',')) {
        const size_t begin = token.find_first_not_of(' ');
        if (begin != std::string::npos) shape.push_back(static_cast<size_t>(std::stoull(token.substr(begin))));
    }
    size_t elements = 1;
    for (auto dimension : shape) elements *= dimension;
    const size_t element_bytes = dtype.find("i8") != std::string::npos ? 8 : 1;
    const size_t body = header_start + header_size;
    if (elements * element_bytes != data.size() - body) throw std::runtime_error("NPY size mismatch in " + name);
    return {dtype, shape, std::vector<uint8_t>(data.begin() + body, data.end())};
}

std::map<std::string, NpyArray> read_npz(const std::string& path) {
    const auto archive = read_binary(path);
    size_t eocd = std::string::npos;
    for (size_t at = archive.size() >= 22 ? archive.size() - 22 : 0; at > 0; --at) {
        if (read32(archive, at) == 0x06054b50u) { eocd = at; break; }
    }
    if (eocd == std::string::npos) throw std::runtime_error("invalid NPZ archive");
    const uint16_t count = read16(archive, eocd + 10);
    size_t cursor = read32(archive, eocd + 16);
    std::map<std::string, NpyArray> result;
    for (uint16_t entry = 0; entry < count; ++entry) {
        if (read32(archive, cursor) != 0x02014b50u) throw std::runtime_error("invalid NPZ central directory");
        const uint16_t method = read16(archive, cursor + 10);
        const size_t compressed = read32(archive, cursor + 20);
        const size_t uncompressed = read32(archive, cursor + 24);
        const size_t name_size = read16(archive, cursor + 28);
        const size_t extra_size = read16(archive, cursor + 30);
        const size_t comment_size = read16(archive, cursor + 32);
        const size_t local = read32(archive, cursor + 42);
        const std::string filename(reinterpret_cast<const char*>(archive.data() + cursor + 46), name_size);
        if (read32(archive, local) != 0x04034b50u) throw std::runtime_error("invalid NPZ local entry");
        const size_t data_at = local + 30 + read16(archive, local + 26) + read16(archive, local + 28);
        if (data_at + compressed > archive.size()) throw std::runtime_error("truncated NPZ member");
        std::vector<uint8_t> member;
        if (method == 0) member.assign(archive.begin() + data_at, archive.begin() + data_at + compressed);
        else if (method == 8) member = inflate_raw(archive.data() + data_at, compressed, uncompressed);
        else throw std::runtime_error("unsupported NPZ compression method");
        std::string key = filename;
        if (key.size() > 4 && key.substr(key.size() - 4) == ".npy") key.resize(key.size() - 4);
        result.emplace(key, parse_npy(member, filename));
        cursor += 46 + name_size + extra_size + comment_size;
    }
    return result;
}

int64_t little_i64(const std::vector<uint8_t>& bytes, size_t index) {
    uint64_t value = 0;
    for (size_t byte = 0; byte < 8; ++byte) value |= uint64_t(bytes[index * 8 + byte]) << (byte * 8);
    return static_cast<int64_t>(value);
}

Target load_target(const std::string& path) {
    const json j = read_json(path);
    if (j.value("schema_version", 0) != 1) throw std::runtime_error("unsupported target schema_version");
    Target t;
    t.processor_count = j.at("processor_count").get<int>();
    t.model_processors = j.at("model_processor_ids").get<std::vector<int>>();
    const auto reserved = j.at("forwarding_reserved_processor_ids").get<std::vector<int>>();
    t.forwarding_processors.insert(reserved.begin(), reserved.end());
    if (j.contains("placement_policy"))
        throw std::runtime_error("remove placement_policy; the compiler now uses joint NPB tiling");
    t.max_inputs = j.at("max_inputs_per_neuron_block").get<int>();
    t.max_neurons = j.at("max_neurons_per_neuron_block").get<int>();
    t.max_values = j.value("max_values_per_layer", 256);
    if (t.max_inputs <= 0 || t.max_inputs > 256 || t.max_neurons <= 0 || t.max_neurons > 32 ||
        t.max_values <= 0 || t.max_values > 256)
        throw std::runtime_error("target exceeds supported NPB or layer dimensions");
    t.max_parameter_bytes = j.at("max_parameter_bytes").get<size_t>();
    t.forwarding_parameter_bytes = j.at("forwarding_reserved_parameter_bytes").get<size_t>();
    t.metadata_bytes = j.at("metadata_bytes").get<int>();
    t.forwarding_metadata_bytes = j.at("forwarding_metadata_bytes").get<int>();
    t.input_bitwidth = j.at("input_bitwidth").get<int>();
    t.max_accumulator_bitwidth = j.at("max_accumulator_bitwidth").get<int>();
    t.input_header_id = j.at("input_header_id").get<int>();
    t.hidden_header_id = j.at("hidden_header_id").get<int>();
    t.prediction_header_id = j.at("prediction_header_id").get<int>();
    if (t.processor_count != 16 || t.input_bitwidth != 16 || t.max_accumulator_bitwidth > 63)
        throw std::runtime_error("target exceeds compiled behavioral dataplane limits");
    if (t.metadata_bytes <= 0 || t.metadata_bytes > 512 || t.forwarding_metadata_bytes < 0 ||
        t.forwarding_metadata_bytes > t.metadata_bytes)
        throw std::runtime_error("invalid behavioral metadata capacity");
    if (t.input_header_id != 30 || t.prediction_header_id != 28)
        throw std::runtime_error("behavioral run RPC requires input_header_id 30 and prediction_header_id 28");
    std::set<int> seen;
    for (int processor : t.model_processors) {
        if (processor < 0 || processor >= t.processor_count || t.forwarding_processors.count(processor) || !seen.insert(processor).second)
            throw std::runtime_error("invalid or reserved model processor id in target");
    }
    if (t.model_processors.empty() || t.model_processors.front() != 0)
        throw std::runtime_error("behavioral model execution requires model_processor_ids to start at 0");
    return t;
}

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

std::vector<Layer> load_layers(const json& root, const std::map<std::string, NpyArray>& arrays,
                               std::vector<std::string>& features, std::string& task_type,
                               json& class_mapping, const Target& target) {
    require(root.at("schema").at("identifier") == "dataplaneml.software-primitive-graph", "unsupported graph schema");
    require(root.at("schema").at("version") == "3.0.0", "unsupported graph schema version");
    const auto& inputs = root.at("graph").at("inputs");
    require(inputs.size() == 1, "exactly one model input is required");
    require(inputs.at(0).at("integer_bits").get<int>() == target.input_bitwidth, "input width is unsupported by target");
    features = inputs.at(0).at("feature_order").get<std::vector<std::string>>();
    require(features.size() == inputs.at(0).at("scale_exponents").size(), "feature order/scale count mismatch");
    task_type = root.at("task").at("type").get<std::string>();
    class_mapping = root.at("task").at("class_mapping");
    const std::string decision = root.at("task").at("decision").get<std::string>();
    require((task_type == "binary_classification" && decision == "logit_greater_than_or_equal_to_zero") ||
            (task_type == "multiclass_classification" && decision == "argmax_lowest_index_on_tie"),
            "unsupported classification semantics");
    const auto& encoding = root.at("weight_encoding");
    require(encoding.at("storage_bytes") == 1 && encoding.at("zero_code") == 0 &&
            encoding.at("positive").at("exponent_formula") == "code - 9" &&
            encoding.at("negative").at("exponent_formula") == "code - 20" &&
            encoding.at("other_codes") == "invalid", "unsupported weight encoding");
    const auto& numerical = root.at("numerical_configuration");
    require(numerical.at("rounding") == "nearest_even" && numerical.at("saturation") == true,
            "only nearest-even saturating arithmetic is implemented");
    require(numerical.at("input_bits").get<int>() == 16 && numerical.at("hidden_activation_bits").get<int>() == 16,
            "only signed 16-bit input/hidden values are implemented");

    std::vector<json> nodes;
    for (const auto& node : root.at("graph").at("nodes")) nodes.push_back(node);
    std::sort(nodes.begin(), nodes.end(), [](const json& a, const json& b) { return a.at("order").get<int>() < b.at("order").get<int>(); });
    require(!nodes.empty() && nodes.size() % 2 == 0, "graph must contain dense/activation pairs");
    std::vector<Layer> layers;
    int previous_outputs = static_cast<int>(features.size());
    std::string previous_id = inputs.at(0).at("id").get<std::string>();
    std::set<std::pair<std::string, std::string>> expected_connections;
    for (size_t at = 0; at < nodes.size(); at += 2) {
        const auto& dense = nodes[at];
        const auto& activation = nodes[at + 1];
        require(dense.at("primitive") == "neuron_block", "unsupported graph operation " + dense.at("primitive").get<std::string>());
        const std::string act = activation.at("primitive").get<std::string>();
        require(act == "relu" || act == "identity", "unsupported activation " + act);
        require(dense.at("primitive_version") == "1.0.0" && activation.at("primitive_version") == "1.0.0",
                "unsupported primitive version");
        const std::string dense_id = dense.at("id").get<std::string>();
        const std::string activation_id = activation.at("id").get<std::string>();
        expected_connections.insert({previous_id, dense_id});
        expected_connections.insert({dense_id, activation_id});
        const int layer_inputs = dense.at("input_shape").at(1).get<int>();
        const int layer_outputs = dense.at("output_shape").at(1).get<int>();
        require(layer_inputs == previous_outputs && activation.at("input_shape").at(1).get<int>() == layer_outputs,
                "graph dimensions or dependencies are inconsistent");
        require(layer_inputs > 0 && layer_inputs <= target.max_values &&
                layer_outputs > 0 && layer_outputs <= target.max_values,
                "layer exceeds supported feature or neuron vector dimensions");
        const auto& wr = dense.at("parameters").at("weights");
        const auto& br = dense.at("parameters").at("bias");
        require(wr.at("archive") == "params.npz" && wr.at("dtype") == "uint8" &&
                wr.at("layout") == "input_output" && wr.at("encoding") == "pow2_code_v1",
                "unsupported weight parameter reference");
        require(br.at("archive") == "params.npz" && br.at("dtype") == "int64_container",
                "unsupported bias parameter reference");
        const auto& weights = arrays.at(wr.at("key").get<std::string>());
        const auto& biases = arrays.at(br.at("key").get<std::string>());
        require(weights.shape == std::vector<size_t>({size_t(layer_inputs), size_t(layer_outputs)}) &&
                (weights.dtype == "|u1" || weights.dtype == "<u1"), "weight array shape/dtype mismatch");
        require(biases.shape == std::vector<size_t>({size_t(layer_outputs)}) &&
                (biases.dtype == "<i8" || biases.dtype == "|i8"), "bias array shape/dtype mismatch");
        for (auto code : weights.bytes) require(code <= 22, "invalid power-of-two weight code");
        Layer layer;
        layer.index = static_cast<int>(layers.size());
        layer.inputs = layer_inputs;
        layer.outputs = layer_outputs;
        layer.activation = act;
        layer.weights = weights.bytes;
        for (int output = 0; output < layer_outputs; ++output) layer.biases.push_back(little_i64(biases.bytes, output));
        const auto& semantics = dense.at("integer_semantics");
        layer.input_scales = semantics.at("input_scale_exponents").get<std::vector<int32_t>>();
        layer.accumulator_scale = semantics.at("accumulator_scale_exponent").get<int32_t>();
        layer.accumulator_bits = semantics.at("accumulator_bits").get<uint32_t>();
        layer.output_scale = activation.at("integer_semantics").at("output_scale_exponent").is_null()
            ? layer.accumulator_scale : activation.at("integer_semantics").at("output_scale_exponent").get<int32_t>();
        require(layer.input_scales.size() == size_t(layer.inputs), "layer input-scale count mismatch");
        require(layer.accumulator_bits >= 2 && layer.accumulator_bits <= uint32_t(target.max_accumulator_bitwidth),
                "layer accumulator width exceeds behavioral integer support");
        require(semantics.at("alignment") == "left_shift_product_to_common_accumulator_scale" &&
                semantics.at("partial_sum_order") == "combine_all_input_tile_partials_then_add_bias_once" &&
                semantics.at("rounding") == "nearest_ties_to_even" && semantics.at("overflow") == "saturate",
                "unsupported integer semantics");
        require(br.at("encoded_width_bits").get<int>() <= target.max_accumulator_bitwidth &&
                br.at("scale_exponent").get<int32_t>() == layer.accumulator_scale, "unsupported bias encoding");
        require(semantics.at("required_accumulator_bits").get<uint32_t>() <= layer.accumulator_bits,
                "declared accumulator width is below the exported bound");
        std::vector<unsigned __int128> absolute_bound(layer.outputs);
        for (int input = 0; input < layer.inputs; ++input) {
            for (int output = 0; output < layer.outputs; ++output) {
                const uint8_t code = layer.weights[input * layer.outputs + output];
                if (code == 0) continue;
                const int exponent = code <= 11 ? code - 9 : code - 20;
                const int64_t shift = int64_t(layer.input_scales[input]) + exponent - layer.accumulator_scale;
                require(shift >= 0 && shift <= 62, "exported product alignment requires an unsafe shift");
                absolute_bound[output] += static_cast<unsigned __int128>(32768) << shift;
            }
        }
        layer.partials_fit_scratch = std::all_of(absolute_bound.begin(), absolute_bound.end(), [](auto bound) {
            return bound <= uint64_t(std::numeric_limits<int64_t>::max());
        });
        layers.push_back(std::move(layer));
        previous_outputs = layer_outputs;
        previous_id = activation_id;
    }
    std::set<std::pair<std::string, std::string>> actual_connections;
    for (const auto& connection : root.at("graph").at("connections"))
        actual_connections.insert({connection.at("from").get<std::string>(), connection.at("to").get<std::string>()});
    require(actual_connections == expected_connections, "graph connections are not a simple dependent MLP chain");
    const auto& outputs = root.at("graph").at("outputs");
    require(outputs.size() == 1 && outputs.at(0).at("id") == previous_id &&
            outputs.at(0).at("semantics") == "integer_logits", "unsupported graph output semantics");
    require(layers.back().activation == "identity", "final exported layer must use identity activation");
    require(task_type != "binary_classification" || layers.back().outputs == 1, "binary model must have one logit");
    return layers;
}

struct LayerTiling {
    int feature_groups;
    int neuron_groups;
    int max_features;
    int max_neurons;
    int scratch_bytes;
    uint64_t squared_work;
};

struct TilingPlan {
    std::vector<LayerTiling> layers;
    int stages = 0;
    int max_features = 0;
    int max_neurons = 0;
    int scratch_bytes = 0;
    int peak_work = 0;
    uint64_t squared_work = 0;

    auto score() const {
        return std::make_tuple(-stages, peak_work, max_features * max_neurons, scratch_bytes, squared_work);
    }

    size_t parameter_bytes() const {
        return size_t(stages) * max_neurons * (max_features + sizeof(int64_t));
    }
};

int group_width(int width, int groups, int group) {
    return width / groups + (group < width % groups ? 1 : 0);
}

int tile_work(int inputs, int outputs, bool continued, bool complete, bool classify) {
    // Count weight terms, partial-sum reads, neuron finalization and class comparisons.
    return outputs * (inputs + int(continued) + int(complete) + int(complete && classify));
}

std::vector<LayerTiling> tile_choices(const Layer& layer, bool final, const Target& target, int scratch_budget) {
    const int stages = static_cast<int>(target.model_processors.size());
    std::vector<LayerTiling> choices;
    for (int features = 1; features <= std::min(stages, layer.inputs); ++features) {
        if (features > 1 && !layer.partials_fit_scratch) break;
        const int max_features = group_width(layer.inputs, features, 0);
        if (max_features > target.max_inputs) continue;
        for (int neurons = 1; neurons <= std::min(stages / features, layer.outputs); ++neurons) {
            const int max_neurons = group_width(layer.outputs, neurons, 0);
            const int scratch = (features > 1 ? max_neurons * int(sizeof(int64_t)) : 0)
                              + (final && neurons > 1 ? 16 : 0);
            if (max_neurons > target.max_neurons || scratch > scratch_budget) continue;
            LayerTiling choice{features, neurons, max_features, max_neurons, scratch, 0};
            for (int group = 0; group < neurons; ++group) {
                const int outputs = group_width(layer.outputs, neurons, group);
                for (int slice = 0; slice < features; ++slice) {
                    const int inputs = group_width(layer.inputs, features, slice);
                    const int work = tile_work(inputs, outputs, slice != 0, slice + 1 == features, final);
                    choice.squared_work += uint64_t(work) * work;
                }
            }
            choices.push_back(choice);
        }
    }
    return choices;
}

void search_tilings(const std::vector<std::vector<LayerTiling>>& choices, int available, size_t parameter_budget,
                    const TilingPlan& current, TilingPlan& best) {
    const size_t index = current.layers.size();
    if (index == choices.size()) {
        auto candidate = current;
        for (size_t i = 0; i < choices.size(); ++i) {
            const bool continued = candidate.layers[i].feature_groups > 1;
            const bool final = i + 1 == choices.size();
            // The last feature slice sees all applicable overhead.
            const int work = tile_work(candidate.max_features, candidate.max_neurons, continued, true, final);
            candidate.peak_work = std::max(candidate.peak_work, work);
        }
        if (best.layers.empty() || candidate.score() < best.score()) best = std::move(candidate);
        return;
    }
    for (const auto& choice : choices[index]) {
        // Each remaining layer needs at least one block.
        const int stages = current.stages + choice.feature_groups * choice.neuron_groups;
        if (stages + static_cast<int>(choices.size() - index - 1) > available) continue;
        auto next = current;
        next.layers.push_back(choice);
        next.stages = stages;
        next.max_features = std::max(next.max_features, choice.max_features);
        next.max_neurons = std::max(next.max_neurons, choice.max_neurons);
        next.scratch_bytes = std::max(next.scratch_bytes, choice.scratch_bytes);
        next.squared_work += choice.squared_work;
        if (next.parameter_bytes() <= parameter_budget)
            search_tilings(choices, available, parameter_budget, next, best);
    }
}

int packet_metadata_bytes(const std::vector<Layer>& layers, const Target& target) {
    int bytes = target.forwarding_metadata_bytes + 2 * layers.front().inputs + 2;
    for (size_t i = 0; i + 1 < layers.size(); ++i) bytes += 2 * layers[i].outputs;
    return bytes;
}

TilingPlan plan_tiles(const std::vector<Layer>& layers, const Target& target) {
    const int scratch_budget = target.metadata_bytes - packet_metadata_bytes(layers, target);
    require(scratch_budget >= 0, "model intermediate storage exceeds metadata capacity");
    std::vector<std::vector<LayerTiling>> choices;
    for (size_t i = 0; i < layers.size(); ++i)
        choices.push_back(tile_choices(layers[i], i + 1 == layers.size(), target, scratch_budget));

    // Enumerating the joint plans is bounded by the 16 processor slots in the target.
    require(target.forwarding_parameter_bytes <= target.max_parameter_bytes,
            "forwarding reservation exceeds parameter capacity");
    TilingPlan best;
    search_tilings(choices, static_cast<int>(target.model_processors.size()),
                   target.max_parameter_bytes - target.forwarding_parameter_bytes, {}, best);
    require(!best.layers.empty(), "no fixed NPB tiling fits the processor, parameter and scratch capacities");
    return best;
}

std::vector<Placement> place(const std::vector<Layer>& layers, const Target& target, const TilingPlan& plan) {
    std::vector<Placement> result;
    int hidden_offset = 0;
    for (size_t index = 0; index < layers.size(); ++index) {
        const auto& layer = layers[index];
        const auto& tile = plan.layers[index];
        const bool final = index + 1 == layers.size();
        const int input_offset = index == 0 ? 0 : hidden_offset - layers[index - 1].outputs * 16;
        int output_begin = 0;
        for (int group = 0; group < tile.neuron_groups; ++group) {
            const int outputs = group_width(layer.outputs, tile.neuron_groups, group);
            int input_begin = 0;
            // Finish all feature slices for this output group before reusing its scratch.
            for (int slice = 0; slice < tile.feature_groups; ++slice) {
                const int inputs = group_width(layer.inputs, tile.feature_groups, slice);
                const int context = static_cast<int>(result.size());
                result.push_back({target.model_processors[context], context, int(index), input_begin, inputs,
                                  output_begin, outputs, index == 0 ? target.input_header_id : target.hidden_header_id,
                                  input_offset + input_begin * 16, final ? target.prediction_header_id : target.hidden_header_id,
                                  final ? 0 : hidden_offset + output_begin * 16, final});
                input_begin += inputs;
            }
            output_begin += outputs;
        }
        if (!final) hidden_offset += layer.outputs * 16;
    }
    return result;
}

json default_matcher(int next) {
    return json::array({{{"id", 0}, {"match_type", "EXACT"}, {"miss_action_id", 0}, {"no_table", 1},
                         {"field_infos", json::array()}, {"key_memory", json::array()},
                         {"action_to_proc", json::array({{{"action_id", 0}, {"proc_id", next}}})}}});
}

json default_gateway(int next) {
    (void)next;
    return {{"expressions", json::array()}, {"next_table", {{"default", {{"type", "TABLE"}, {"value", 0}}}, {"entries", json::array()}}}};
}

json build_outputs(const json& graph, const std::vector<Layer>& layers, const std::vector<Placement>& placements,
                   const Target& target, const TilingPlan& plan, const std::vector<std::string>& features,
                   const std::string& task_type, const json& class_mapping, json& processors) {
    json contexts = json::array();
    json stage_work = json::array();
    uint64_t total_weight_terms = 0;
    uint64_t peak_weight_terms = 0;
    const int slots_per_stage = plan.max_features * plan.max_neurons;
    int hidden_bits = 0;
    for (size_t i = 0; i + 1 < layers.size(); ++i) hidden_bits += layers[i].outputs * 16;
    const int input_bytes = (layers.front().inputs * 16 + 7) / 8;
    const int hidden_bytes = (hidden_bits + 7) / 8;
    const int prediction_bytes = 2;
    const int metadata_bytes = packet_metadata_bytes(layers, target);
    for (size_t pi = 0; pi < placements.size(); ++pi) {
        const auto& p = placements[pi];
        const auto& layer = layers[p.layer];
        const bool complete = p.input_begin + p.input_count == layer.inputs;
        const uint64_t weight_terms = uint64_t(p.input_count) * p.output_count;
        total_weight_terms += weight_terms;
        peak_weight_terms = std::max(peak_weight_terms, weight_terms);
        stage_work.push_back({{"processor_id", p.processor}, {"layer_index", p.layer},
                              {"input_begin", p.input_begin}, {"input_count", p.input_count},
                              {"output_begin", p.output_begin}, {"output_count", p.output_count},
                              {"weight_terms", weight_terms}, {"weight_slots", slots_per_stage},
                              {"estimated_work", tile_work(plan.max_features, plan.max_neurons, p.input_begin != 0,
                                                           complete, p.classify)}});
        std::vector<uint8_t> weights(slots_per_stage, 0);
        for (int neuron = 0; neuron < p.output_count; ++neuron)
            for (int feature = 0; feature < p.input_count; ++feature)
                weights[neuron * plan.max_features + feature] =
                    layer.weights[size_t(p.input_begin + feature) * layer.outputs + p.output_begin + neuron];
        std::vector<int64_t> biases(plan.max_neurons, 0);
        if (complete) {
            std::copy_n(layer.biases.begin() + p.output_begin, p.output_count, biases.begin());
        }
        std::vector<int32_t> scales(plan.max_features, 0);
        std::copy_n(layer.input_scales.begin() + p.input_begin, p.input_count, scales.begin());
        contexts.push_back({{"id", p.context}, {"num_inputs", plan.max_features}, {"num_neurons", plan.max_neurons},
            {"valid_input_count", p.input_count}, {"valid_neuron_count", p.output_count},
            {"layer_index", p.layer}, {"layer_input_count", layer.inputs}, {"input_begin", p.input_begin},
            {"layer_output_neurons", layer.outputs}, {"output_begin", p.output_begin},
            {"input_bitwidth", 16}, {"output_bitwidth", 16}, {"inputs_signed", true}, {"weights_signed", true},
            {"weight_encoding", "pow2_code_v1"}, {"weights", weights}, {"biases", biases},
            {"input_scale_exponents", scales}, {"accumulator_scale_exponent", layer.accumulator_scale},
            {"accumulator_bitwidth", layer.accumulator_bits}, {"output_scale_exponent", layer.output_scale},
            {"rounding", "nearest_even"}, {"overflow", "saturate"},
            {"activation", p.classify ? "none" : layer.activation},
            {"classification", p.classify ? (task_type == "binary_classification" ? "binary_threshold" : "multiclass_argmax") : "none"}});
        const int output_bits = p.classify ? 16 : p.output_count * 16;
        json primitive = {{"lvalue", {{"header_id", p.output_header}, {"field_internal_offset", p.output_offset_bits},
                                      {"field_length", output_bits}, {"type", "FIELD"}}},
                          {"rvalue", {{"type", "EXPR"}, {"value", {{"op", "npb"},
                              {"left", {{"type", "FIELD"}, {"value", {{"header_id", p.input_header},
                                  {"field_internal_offset", p.input_offset_bits}, {"field_length", p.input_count * 16}, {"type", "FIELD"}}}}},
                              {"right", {{"type", "CONST"}, {"value", p.context}}}}}}}};
        const int next = pi + 1 < placements.size() ? placements[pi + 1].processor : -1;
        processors["processor_" + std::to_string(p.processor)] = {{"id", p.processor},
            {"parser", {{"levels", json::array()}, {"parser_level", 0}}}, {"gateway", default_gateway(next)},
            {"matcher", default_matcher(next)}, {"executor", json::array({{{"id", 0}, {"parameter_num", 0},
                {"primitives", json::array({primitive})}}})}, {"metadata", json::array()}, {"next_proc", next}};
    }
    json metadata = json::array({{{"id", 31}, {"length", target.forwarding_metadata_bytes}, {"offset", 0}},
                                 {{"id", target.input_header_id}, {"length", input_bytes}, {"offset", target.forwarding_metadata_bytes}},
                                 {{"id", target.hidden_header_id}, {"length", hidden_bytes}, {"offset", target.forwarding_metadata_bytes + input_bytes}},
                                 {{"id", target.prediction_header_id}, {"length", prediction_bytes}, {"offset", target.forwarding_metadata_bytes + input_bytes + hidden_bytes}}});
    return {{"model_name", graph.at("task").at("name")}, {"metadata", metadata},
            {"neuron_primitive_contexts", contexts},
            {"model_io", {{"input", {{"header_id", target.input_header_id}, {"bitwidth", 16},
                {"signed", true}, {"feature_order", features}, {"scale_exponents", graph.at("graph").at("inputs").at(0).at("scale_exponents")}}},
                {"prediction", {{"header_id", target.prediction_header_id}, {"bitwidth", 16},
                    {"task_type", task_type}, {"class_mapping", class_mapping}}}}},
            {"placement", {{"active_processor_count", placements.size()},
                {"policy", "fixed_npb"}, {"blocks_per_active_stage", 1},
                {"npb_input_capacity", plan.max_features}, {"npb_neuron_capacity", plan.max_neurons},
                {"peak_estimated_work", plan.peak_work},
                {"weight_slots_per_stage", slots_per_stage}, {"total_weight_slots", placements.size() * slots_per_stage},
                {"total_weight_terms", total_weight_terms}, {"peak_weight_terms_per_stage", peak_weight_terms},
                {"stage_work", stage_work}, {"parameter_bytes", plan.parameter_bytes()},
                {"forwarding_reserved_parameter_bytes", target.forwarding_parameter_bytes},
                {"packet_metadata_bytes", metadata_bytes}, {"scratch_bytes", plan.scratch_bytes},
                {"metadata_bytes", metadata_bytes + plan.scratch_bytes}, {"timing_feasibility", "unknown"}}}};
}

void write_json(const std::string& path, const json& value) {
    std::ofstream output(path);
    if (!output) throw std::runtime_error("unable to write " + path);
    output << value.dump(2) << '\n';
}

void usage() {
    std::cerr << "Usage: ml_compiler <software-package-dir> [output-dir] [target.json]\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || argc > 4) { usage(); return 1; }
    try {
        const std::string package = argv[1];
        const std::string output = argc >= 3 ? argv[2] : ".";
        const std::string target_path = argc >= 4 ? argv[3] : "target.json";
        ensure_directory(output);
        const Target target = load_target(target_path);
        const json graph = read_json(join(package, "graph.json"));
        const auto arrays = read_npz(join(package, "params.npz"));
        std::vector<std::string> features;
        std::string task_type;
        json class_mapping;
        const auto layers = load_layers(graph, arrays, features, task_type, class_mapping, target);
        const auto plan = plan_tiles(layers, target);
        const auto placements = place(layers, target, plan);
        json processors = json::object();
        const json metadata = build_outputs(graph, layers, placements, target, plan, features, task_type, class_mapping, processors);
        write_json(join(output, "metadata_context.json"), metadata);
        write_json(join(output, "processor.json"), processors);
        std::cout << "compiled " << layers.size() << " layers into " << placements.size()
                  << " active IPSA stages; timing feasibility is unknown\n";
    } catch (const std::exception& error) {
        std::cerr << "ml_compiler: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
