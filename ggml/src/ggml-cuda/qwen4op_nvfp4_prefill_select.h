#ifndef QWEN4OP_NVFP4_PREFILL_SELECT_H
#define QWEN4OP_NVFP4_PREFILL_SELECT_H

#include <charconv>
#include <cstdint>
#include <string_view>

namespace qwen4op_nvfp4_prefill {

constexpr std::string_view gate_suffix = ".ffn_gate_exps.weight";
constexpr std::string_view up_suffix = ".ffn_up_exps.weight";

inline bool parse_mask(std::string_view text, uint64_t & result) {
    if (text.substr(0, 2) == "0x") {
        text.remove_prefix(2);
    }
    if (text.empty()) {
        return false;
    }
    uint64_t parsed = 0;
    const auto parsed_end = std::from_chars(text.data(), text.data() + text.size(), parsed, 16);
    if (parsed_end.ec != std::errc{} || parsed_end.ptr != text.data() + text.size()) {
        return false;
    }
    result = parsed;
    return true;
}

inline int tensor_layer(std::string_view tensor, std::string_view role) {
    if (tensor.size() <= 4 + role.size() || tensor.substr(0, 4) != "blk." ||
            tensor.substr(tensor.size() - role.size()) != role) {
        return -1;
    }
    tensor.remove_prefix(4);
    tensor.remove_suffix(role.size());
    unsigned layer = 0;
    const auto parsed_end = std::from_chars(tensor.data(), tensor.data() + tensor.size(), layer);
    return parsed_end.ec == std::errc{} && parsed_end.ptr == tensor.data() + tensor.size() && layer < 64
            ? int(layer) : -1;
}

inline int selected_layer(uint64_t mask, std::string_view weights, const char * fused_gate) {
    int layer = tensor_layer(weights, up_suffix);
    if (fused_gate) {
        if (layer < 0 || tensor_layer(fused_gate, gate_suffix) != layer) {
            return -1;
        }
    } else if (layer < 0) {
        layer = tensor_layer(weights, gate_suffix);
    }
    return layer >= 0 && ((mask >> layer) & 1u) ? layer : -1;
}

} // namespace qwen4op_nvfp4_prefill

#endif
