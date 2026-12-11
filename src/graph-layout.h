#pragma once

#include "compact-pools.h"
#include "ggml.h"
#include <type_traits>

inline char qsa_compact_index_op[] = "qwen4op_qsa_compact_indices_v1";
inline char qsa_compact_mask_op[] = "qwen4op_qsa_compact_mask_v1";
inline constexpr int64_t qsa_descriptor_cells = sizeof(qsa_compact_pools) / sizeof(int32_t);
inline constexpr int64_t qsa_members_and_rep = qsa_compact_pools::width + 1;
static_assert(sizeof(qsa_compact_pools) % sizeof(int32_t) == 0);
static_assert(std::is_trivially_copyable_v<qsa_compact_pools>);

inline bool qsa_shape_input_supported(const ggml_tensor * dst) {
    const ggml_tensor * desc = dst->src[0];
    return desc && !dst->src[1] && desc->type == GGML_TYPE_I32 && ggml_is_vector(desc) &&
           desc->ne[0] == qsa_descriptor_cells && ggml_is_contiguous(desc) && ggml_is_contiguous(dst);
}

inline bool qsa_graph_indices_supported(const ggml_tensor * dst) {
    return qsa_shape_input_supported(dst) && dst->type == GGML_TYPE_I32 && ggml_is_vector(dst) &&
           dst->ne[0] > 0 && dst->ne[0] % qsa_members_and_rep == 0;
}

inline bool qsa_graph_mask_supported(const ggml_tensor * dst) {
    return qsa_shape_input_supported(dst) && dst->type == GGML_TYPE_F16 && ggml_is_matrix(dst) &&
           dst->ne[0] > 0 && dst->ne[1] > 0 && dst->ne[1] <= qsa_compact_pools::token_limit;
}

struct qsa_graph_inputs {
    ggml_tensor * descriptor;
    ggml_tensor * members;
    ggml_tensor * representatives;
    ggml_tensor * mask;
};

inline qsa_graph_inputs qsa_graph_expand(ggml_context * ctx, int64_t pools, int64_t tokens) {
    constexpr int64_t width = qsa_compact_pools::width;
    ggml_tensor * desc = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, qsa_descriptor_cells);
    ggml_set_input(desc);
    ggml_tensor * arguments[] = {desc};
    ggml_tensor * indices = ggml_custom_4d(ctx, GGML_TYPE_I32, pools * qsa_members_and_rep, 1, 1, 1,
                                          arguments, 1, nullptr, GGML_N_TASKS_MAX, qsa_compact_index_op);
    ggml_tensor * members = ggml_view_2d(ctx, indices, width, pools, width * sizeof(int32_t), 0);
    ggml_tensor * representatives = ggml_view_1d(ctx, indices, pools, pools * width * sizeof(int32_t));
    ggml_tensor * mask = ggml_custom_4d(ctx, GGML_TYPE_F16, pools, tokens, 1, 1,
                                       arguments, 1, nullptr, GGML_N_TASKS_MAX, qsa_compact_mask_op);
    return {desc, members, representatives, mask};
}
