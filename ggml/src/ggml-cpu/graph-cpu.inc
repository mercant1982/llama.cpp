#include "graph-layout.h"
#include <cstring>

static qsa_compact_pools qsa_read_compact_descriptor(const ggml_tensor * dst) {
    qsa_compact_pools shape;
    std::memcpy(&shape, dst->src[0]->data, sizeof(shape));
    GGML_ASSERT(shape.real_pools >= shape.linear_pools &&
                shape.real_pools - shape.linear_pools <= qsa_compact_pools::suffix_limit &&
                shape.tokens > 0 && shape.tokens <= qsa_compact_pools::token_limit);
    return shape;
}

static void qsa_graph_indices_cpu(const ggml_compute_params * params, ggml_tensor * dst) {
    GGML_ASSERT(qsa_graph_indices_supported(dst));
    constexpr int64_t width = qsa_compact_pools::width;
    const int64_t pools = dst->ne[0] / qsa_members_and_rep;
    const auto shape = qsa_read_compact_descriptor(dst);
    GGML_ASSERT(shape.real_pools < pools);
    auto * members = static_cast<int32_t *>(dst->data);
    auto * representatives = members + pools * width;
    for (int64_t pool = pools * params->ith / params->nth; pool < pools * (params->ith + 1) / params->nth; ++pool) {
        for (int64_t offset = 0; offset < width; ++offset) {
            members[pool * width + offset] = shape.member(pool, offset);
        }
        representatives[pool] = shape.representative(pool);
    }
}

static void qsa_graph_mask_cpu(const ggml_compute_params * params, ggml_tensor * dst) {
    GGML_ASSERT(qsa_graph_mask_supported(dst));
    const int64_t pools = dst->ne[0];
    const int64_t total = ggml_nelements(dst);
    const auto shape = qsa_read_compact_descriptor(dst);
    GGML_ASSERT(shape.tokens == dst->ne[1] && shape.real_pools < pools);
    auto * mask = static_cast<ggml_fp16_t *>(dst->data);
    for (int64_t i = total * params->ith / params->nth; i < total * (params->ith + 1) / params->nth; ++i) {
        mask[i] = i % pools < shape.visible[i / pools] ? 0x0000 : 0xfc00;
    }
}
