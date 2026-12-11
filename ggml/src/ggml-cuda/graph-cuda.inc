#include "graph-layout.h"

static __global__ void qsa_graph_indices_device(const qsa_compact_pools * shape, uint32_t pools,
        int4 * members, int32_t * representatives) {
    const uint32_t pool = blockIdx.x * blockDim.x + threadIdx.x;
    if (pool < pools) {
        const int4 cells = make_int4(shape->member(pool, 0), shape->member(pool, 1),
                                    shape->member(pool, 2), shape->member(pool, 3));
        members[pool] = cells;
        representatives[pool] = shape->representative(pool);
    }
}

static __global__ void qsa_graph_mask_device(const qsa_compact_pools * shape, uint32_t pools, uint16_t * mask) {
    const uint32_t pool = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t token = blockIdx.y;
    if (pool < pools) {
        mask[static_cast<size_t>(token) * pools + pool] = pool < shape->visible[token] ? 0x0000 : 0xfc00;
    }
}

static void qsa_graph_indices_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static const bool seen = [] { GGML_LOG_INFO("QWEN4OP_QSA_DEVICE_KERNEL indices\n"); return true; }();
    (void) seen;
    constexpr uint32_t block = 256;
    const uint32_t pools = dst->ne[0] / qsa_members_and_rep;
    const auto * shape = static_cast<const qsa_compact_pools *>(dst->src[0]->data);
    auto * members = static_cast<int4 *>(dst->data);
    auto * representatives = reinterpret_cast<int32_t *>(members + pools);
    qsa_graph_indices_device<<<(pools + block - 1) / block, block, 0, ctx.stream()>>>(shape, pools, members, representatives);
}

static void qsa_graph_mask_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static const bool seen = [] { GGML_LOG_INFO("QWEN4OP_QSA_DEVICE_KERNEL mask\n"); return true; }();
    (void) seen;
    constexpr uint32_t block = 256;
    const uint32_t pools = dst->ne[0];
    const dim3 grid((pools + block - 1) / block, dst->ne[1]);
    qsa_graph_mask_device<<<grid, block, 0, ctx.stream()>>>(static_cast<const qsa_compact_pools *>(dst->src[0]->data),
                                                          pools, static_cast<uint16_t *>(dst->data));
}
