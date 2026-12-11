#include <cstdlib>
#include <cstring>
#include "internal-ops.cuh"

#define CUDA_SAXPY_BLOCK_SIZE 256

// dst = a*x + y
static __global__ void saxpy_f32(const float * x, const float * y, float * dst, const float a, const int64_t n) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = a*x[i] + y[i];
}

static bool ggml_cuda_internal_saxpy_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * y = op->src[1];

    return x != nullptr && y != nullptr &&
        x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_are_same_shape(x, op) && ggml_are_same_shape(y, op) &&
        ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(op);
}

static void ggml_cuda_internal_saxpy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * y = dst->src[1];

    float a;
    memcpy(&a, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(a));

    const int64_t n          = ggml_nelements(dst);
    const int64_t num_blocks = (n + CUDA_SAXPY_BLOCK_SIZE - 1) / CUDA_SAXPY_BLOCK_SIZE;

    saxpy_f32<<<num_blocks, CUDA_SAXPY_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) y->data, (float *) dst->data, a, n);
}

// Decode-only Qwen4 scan. Score arithmetic follows lightning_indexer_kernel_vec.
// Read the same 128 values GET_ROWS would materialize, with its exact conversion routines.
#include "convert.cuh"
#include "dequantize.cuh"
#include <atomic>

static bool qsa_decode_supported(const ggml_tensor * dst) {
    const auto * q = dst->src[0], * k = dst->src[1], * w = dst->src[2], * mask = dst->src[3], * ids = dst->src[4];
    if (!q || !k || !w || !mask || !ids || dst->src[5]) {
        return false;
    }
    const int64_t n = q->ne[2], p = ids->ne[0];
    return n >= 1 && n <= 4 && p > 0 && p <= k->ne[1] && p < INT_MAX && k->ne[1] < INT_MAX &&
        q->type == GGML_TYPE_F32 && q->ne[0] == 128 && q->ne[1] == 4 && q->ne[3] == 1 &&
        q->nb[0] == sizeof(float) && q->nb[1] % 16 == 0 && q->nb[2] % 16 == 0 &&
        (k->type == GGML_TYPE_Q4_0 || k->type == GGML_TYPE_F8_E4M3) && k->ne[0] == 128 &&
        ggml_is_matrix(k) && ggml_is_contiguous_rows(k) &&
        (k->nb[1] == ggml_row_size(k->type, 256) ||
            (k->type == GGML_TYPE_Q4_0 && k->nb[1] == ggml_row_size(k->type, 128))) &&
        ids->type == GGML_TYPE_I32 && ggml_is_vector(ids) && ggml_is_contiguous(ids) &&
        w->type == GGML_TYPE_F32 && w->ne[0] == 4 && w->ne[1] == n && ggml_is_matrix(w) && ggml_is_contiguous(w) &&
        mask->type == GGML_TYPE_F16 && mask->ne[0] == p && mask->ne[1] == n && ggml_is_matrix(mask) && ggml_is_contiguous(mask) &&
        dst->type == GGML_TYPE_F32 && dst->ne[0] == p && dst->ne[1] == n && ggml_is_matrix(dst) && ggml_is_contiguous(dst);
}

template<ggml_type type>
static __device__ __forceinline__ float qsa_key(const char * row, int i) {
    if constexpr (type == GGML_TYPE_Q4_0) {
        float2 pair;
        dequantize_q4_0(row, i / 32, i % 16, pair);
        return (i & 16) ? pair.y : pair.x;
    } else {
        return ggml_cuda_cast<float>(reinterpret_cast<const ggml_fp8_e4m3_t *>(row)[i]);
    }
}

#include "pool-mean.inc"

// One warp per pool and one grid row per query. All four heads share the register-resident key.
// The warp_reduce_sum and the ordering of four lane-local ggml_cuda_mad calls are unchanged.
template<ggml_type type, int share = 1>
static __global__ void qsa_decode_scan(const char * Q, size_t head_stride, size_t token_stride, const char * K,
        size_t row_stride, int cells, const int32_t * ids, const float * W, const half * M, float * dst, int pools) {
    const int lane = threadIdx.x, p = blockIdx.x * blockDim.y + threadIdx.y;
    if (p >= pools) { return; }
    const int cell = ids[p];
    if (cell < 0 || cell >= cells) { asm volatile("trap;"); return; }
    const char * row = K + (size_t) cell * row_stride;
    float key[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        key[j] = qsa_key<type>(row, 4*lane+j);
    }
#pragma unroll
    for (int query = 0; query < share; ++query) {
        const int t = blockIdx.y * share + query;
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float4 q = reinterpret_cast<const float4 *>(Q + t*token_stride + h*head_stride)[lane];
            float dot = 0.0f;
            ggml_cuda_mad(dot, q.x, key[0]);
            ggml_cuda_mad(dot, q.y, key[1]);
            ggml_cuda_mad(dot, q.z, key[2]);
            ggml_cuda_mad(dot, q.w, key[3]);
            const float sum = warp_reduce_sum<WARP_SIZE, true>(dot);
            if (lane == 0) { score += (sum > 0.0f ? sum : 0.0f) * W[4*t+h]; }
        }
        if (lane == 0) { dst[(size_t)t*pools + p] = score + __half2float(M[(size_t)t*pools + p]); }
    }
}

// Paired Q4_0 lanes keep the original 32-lane reduction tree.
static __device__ __forceinline__ void qsa_q4_key4(const block_q4_0 & block, int byte, int shift, float (&values)[4]) {
    uint16_t lo, hi;
    asm("ld.global.u16 %0, [%1];" : "=h"(lo) : "l"(block.qs + byte));
    asm("ld.global.u16 %0, [%1];" : "=h"(hi) : "l"(block.qs + byte + 2));
    const uint32_t packed = ((uint32_t) hi << 16 | lo) >> shift;
    const float d = block.d;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        values[i] = ((int) ((packed >> (8*i)) & 15u) - 8) * d;
    }
}

static __device__ __forceinline__ float qsa_dot4(float4 q, const float (&key)[4]) {
    float dot = 0.0f;
    ggml_cuda_mad(dot, q.x, key[0]);
    ggml_cuda_mad(dot, q.y, key[1]);
    ggml_cuda_mad(dot, q.z, key[2]);
    ggml_cuda_mad(dot, q.w, key[3]);
    return dot;
}

template<int share>
static __global__ void qsa_decode_q4_half_warp(const char * Q, size_t head_stride, size_t token_stride, const char * K,
        size_t row_stride, int cells, const int32_t * ids, const float * W, const half * M, float * dst, int pools) {
    const int lane = threadIdx.x & 15;
    const int p = 2 * (blockIdx.x * blockDim.y + threadIdx.y) + (threadIdx.x >> 4);
    const uint32_t active = __ballot_sync(0xffffffffu, p < pools);
    if (p >= pools) { return; }
    const int cell = ids[p];
    if (cell < 0 || cell >= cells) { asm volatile("trap;"); return; }
    const auto * blocks = reinterpret_cast<const block_q4_0 *>(K + (size_t) cell * row_stride);
    const int byte = (lane & 3) * 4;
    const int shift = (lane & 4) != 0 ? 4 : 0;
    float key0[4], key1[4];
    qsa_q4_key4(blocks[lane / 8], byte, shift, key0);
    qsa_q4_key4(blocks[lane / 8 + 2], byte, shift, key1);
#pragma unroll
    for (int query = 0; query < share; ++query) {
        const int t = blockIdx.y * share + query;
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const auto * q = reinterpret_cast<const float4 *>(Q + t*token_stride + h*head_stride);
            float sum = __fadd_rn(qsa_dot4(q[lane], key0), qsa_dot4(q[lane+16], key1));
#pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1) {
                sum += __shfl_xor_sync(active, sum, offset, 16);
            }
            if (lane == 0) { score += (sum > 0.0f ? sum : 0.0f) * W[4*t+h]; }
        }
        if (lane == 0) { dst[(size_t)t*pools + p] = score + __half2float(M[(size_t)t*pools + p]); }
    }
}

template<int share>
static __global__ void qwen4op_qsa_q4_quarter_warp(const char * Q, size_t head_stride, size_t token_stride, const char * K,
        size_t row_stride, int cells, const int32_t * ids, const float * W, const half * M, float * dst, int pools) {
    const int lane = threadIdx.x & 7;
    const int p = 4 * (blockIdx.x * blockDim.y + threadIdx.y) + (threadIdx.x >> 3);
    const uint32_t active = __ballot_sync(0xffffffffu, p < pools);
    if (p >= pools) { return; }
    const int cell = ids[p];
    if (cell < 0 || cell >= cells) { asm volatile("trap;"); return; }
    const auto * blocks = reinterpret_cast<const block_q4_0 *>(K + (size_t) cell * row_stride);
    const int byte = (lane & 3) * 4;
    const int shift = (lane & 4) != 0 ? 4 : 0;
    float key0[4], key1[4], key2[4], key3[4];
    qsa_q4_key4(blocks[0], byte, shift, key0);
    qsa_q4_key4(blocks[1], byte, shift, key1);
    qsa_q4_key4(blocks[2], byte, shift, key2);
    qsa_q4_key4(blocks[3], byte, shift, key3);
#pragma unroll
    for (int query = 0; query < share; ++query) {
        const int t = blockIdx.y * share + query;
        float score = 0.0f;
#pragma unroll
        for (int head = 0; head < 4; ++head) {
            const auto * q = reinterpret_cast<const float4 *>(Q + t*token_stride + head*head_stride);
            // The original lane tree reduces distance 16 before distance 8.
            const float lo = __fadd_rn(qsa_dot4(q[lane], key0), qsa_dot4(q[lane+16], key2));
            const float hi = __fadd_rn(qsa_dot4(q[lane+8], key1), qsa_dot4(q[lane+24], key3));
            float sum = __fadd_rn(lo, hi);
#pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                sum += __shfl_xor_sync(active, sum, offset, 8);
            }
            if (lane == 0) { score += (sum > 0.0f ? sum : 0.0f) * W[4*t+head]; }
        }
        if (lane == 0) { dst[(size_t)t*pools + p] = score + __half2float(M[(size_t)t*pools + p]); }
    }
}

template<bool wide_load>
static __device__ __forceinline__ void qsa_q4_both_nibbles(
        const block_q4_0 & block, int byte, int index, float (&lo_key)[4], float (&hi_key)[4]) {
    uint32_t packed;
    // With a 4-byte aligned row, 18-byte blocks alternate alignment.
    // The payload starts after the 2-byte FP16 scale, so odd blocks are aligned.
    if (wide_load && (index & 1)) {
        asm("ld.global.u32 %0, [%1];" : "=r"(packed) : "l"(block.qs + byte));
    } else {
        uint16_t lo, hi;
        asm("ld.global.u16 %0, [%1];" : "=h"(lo) : "l"(block.qs + byte));
        asm("ld.global.u16 %0, [%1];" : "=h"(hi) : "l"(block.qs + byte + 2));
        packed = (uint32_t(hi) << 16) | lo;
    }
    const float d = block.d;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t value = packed >> (8*i);
        lo_key[i] = (int(value & 15u) - 8) * d;
        hi_key[i] = (int((value >> 4) & 15u) - 8) * d;
    }
}

#include "graph-layout.h"

template<int share, bool wide_load, bool by_descriptor = false>
static __global__ void qwen4op_qsa_q4_eighth_warp(const char * Q, size_t head_stride, size_t token_stride, const char * K,
        size_t row_stride, int cells, const int32_t * ids, const float * W, const half * M, float * dst, int pools, const qsa_compact_pools * shape) {
    const int lane = threadIdx.x & 3;
    const int p = 8 * (blockIdx.x * blockDim.y + threadIdx.y) + (threadIdx.x >> 2);
    bool visible = true;
    if constexpr (by_descriptor) {
        visible = false;
#pragma unroll
        for (int q = 0; q < share; ++q) {
            visible |= p < static_cast<int>(shape->visible[blockIdx.y * share + q]);
        }
    }
    const uint32_t active = __ballot_sync(0xffffffffu, p < pools && visible);
    if (p >= pools) { return; }
    if constexpr (by_descriptor) {
        if (!visible) {
            if (lane == 0) {
#pragma unroll
                for (int q = 0; q < share; ++q) {
                    dst[(size_t) (blockIdx.y * share + q)*pools + p] = -INFINITY;
                }
            }
            return;
        }
    }
    const int cell = by_descriptor ? p : ids[p];
    if (cell < 0 || cell >= cells) { asm volatile("trap;"); return; }
    const auto * blocks = reinterpret_cast<const block_q4_0 *>(K + (size_t) cell * row_stride);
    const int byte = lane * 4;
    float low[4][4], high[4][4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        qsa_q4_both_nibbles<wide_load>(blocks[b], byte, b, low[b], high[b]);
    }
#pragma unroll
    for (int query = 0; query < share; ++query) {
        const int t = blockIdx.y * share + query;
        float score = 0.0f;
#pragma unroll
        for (int head = 0; head < 4; ++head) {
            const auto * q = reinterpret_cast<const float4 *>(Q + t*token_stride + head*head_stride);
            const float lo02 = __fadd_rn(qsa_dot4(q[lane], low[0]), qsa_dot4(q[lane+16], low[2]));
            const float lo13 = __fadd_rn(qsa_dot4(q[lane+8], low[1]), qsa_dot4(q[lane+24], low[3]));
            const float hi02 = __fadd_rn(qsa_dot4(q[lane+4], high[0]), qsa_dot4(q[lane+20], high[2]));
            const float hi13 = __fadd_rn(qsa_dot4(q[lane+12], high[1]), qsa_dot4(q[lane+28], high[3]));
            const float lo = __fadd_rn(lo02, lo13);
            const float hi = __fadd_rn(hi02, hi13);
            float sum = __fadd_rn(lo, hi);
            sum += __shfl_xor_sync(active, sum, 2, 4);
            sum += __shfl_xor_sync(active, sum, 1, 4);
            if (lane == 0) { score += (sum > 0.0f ? sum : 0.0f) * W[4*t+head]; }
        }
        if (lane == 0) {
            const float mask = by_descriptor ? (p < static_cast<int>(shape->visible[t]) ? 0.0f : -INFINITY) :
                                               __half2float(M[(size_t)t*pools + p]);
            dst[(size_t)t*pools + p] = score + mask;
        }
    }
}

#include "scan-shape.inc"

static void qsa_decode_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto * q = dst->src[0], * k = dst->src[1];
    const int pools = (int) dst->ne[0], queries = (int) dst->ne[1];
    static const bool configured = [] {
        const char * flag = std::getenv("QWEN4OP_QSA_SCAN_SHARE_K");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    const int sharing = configured ? queries : 1;
    static const bool configured_half_warp = [] {
        const char * flag = std::getenv("QWEN4OP_QSA_SCAN_HALF_WARP");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    static const int configured_eighth_warp = [] {
        const char * flag = std::getenv("QWEN4OP_QSA_SCAN_EIGHTH_WARPS");
        if (flag && std::strcmp(flag, "4") == 0) { return 4; }
        if (flag && std::strcmp(flag, "8") == 0) { return 8; }
        return 0;
    }();
    const int eighth_warps = k->type == GGML_TYPE_Q4_0 &&
        (reinterpret_cast<uintptr_t>(k->data) & 1u) == 0 ? configured_eighth_warp : 0;
    static const int configured_quarter_warp = [] {
        const char * flag = std::getenv("QWEN4OP_QSA_SCAN_QUARTER_WARPS");
        if (flag && std::strcmp(flag, "4") == 0) { return 4; }
        if (flag && std::strcmp(flag, "8") == 0) { return 8; }
        return 0;
    }();
    const int quarter_warps = k->type == GGML_TYPE_Q4_0 &&
        (reinterpret_cast<uintptr_t>(k->data) & 1u) == 0 ? configured_quarter_warp : 0;
    const bool half_warp = configured_half_warp && k->type == GGML_TYPE_Q4_0 &&
        (reinterpret_cast<uintptr_t>(k->data) & 1u) == 0;
    const dim3 block(32,8), grid((pools+7)/8,queries / sharing);
    static std::atomic_bool seen[2][4]{};
    if (!seen[k->type == GGML_TYPE_F8_E4M3][queries-1].exchange(true,std::memory_order_relaxed)) {
        GGML_LOG_INFO("QWEN4OP_QSA_SCAN_V1 dispatch type=%s queries=%d pools=%d\n",ggml_type_name(k->type),queries,pools);
        GGML_LOG_INFO("QWEN4OP_QSA_SCAN_ROW_BYTES %zu\n", k->nb[1]);
    }
    if (sharing > 1) {
        static std::atomic_bool logged[4]{};
        if (!logged[queries-1].exchange(true, std::memory_order_relaxed)) {
            GGML_LOG_INFO("QWEN4OP_QSA_SCAN_SHARED_KEY_V1 queries=%d\n", queries);
        }
    }
    const auto launch = [&](auto quant, auto sharing) {
        qsa_decode_scan<decltype(quant)::value, decltype(sharing)::value><<<grid,block,0,ctx.stream()>>>(
            (const char *)q->data,q->nb[1],q->nb[2],(const char *)k->data,k->nb[1],(int)k->ne[1],
            (const int32_t *)dst->src[4]->data,(const float *)dst->src[2]->data,
            (const half *)dst->src[3]->data,(float *)dst->data,pools);
    };
    const auto pick = [&](auto sharing) {
        if (eighth_warps) {
            static std::atomic_bool logged[4]{};
            if (!logged[queries-1].exchange(true, std::memory_order_relaxed)) {
                GGML_LOG_INFO("QWEN4OP_QSA_SCAN_EIGHTH_WARP_V1 queries=%d warps=%d\n", queries, eighth_warps);
            }
            const dim3 eighth_grid((pools+eighth_warps*8-1)/(eighth_warps*8), grid.y);
            const dim3 eighth_block(32, eighth_warps);
            static const bool allow_wide = [] {
                const char * flag = std::getenv("QWEN4OP_QSA_SCAN_ALIGNED_U32");
                return flag && std::strcmp(flag, "1") == 0;
            }();
            const auto launch_eighth = [&](auto wide) {
                qwen4op_qsa_q4_eighth_warp<decltype(sharing)::value, decltype(wide)::value>
                        <<<eighth_grid,eighth_block,0,ctx.stream()>>>(
                    (const char *)q->data,q->nb[1],q->nb[2],(const char *)k->data,k->nb[1],(int)k->ne[1],
                    (const int32_t *)dst->src[4]->data,(const float *)dst->src[2]->data,
                    (const half *)dst->src[3]->data,(float *)dst->data,pools,nullptr);
            };
            const bool aligned = ((reinterpret_cast<uintptr_t>(k->data) | k->nb[1]) & 3u) == 0;
            if (allow_wide && aligned) {
                static std::atomic_bool wide_logged[4]{};
                if (!wide_logged[queries-1].exchange(true, std::memory_order_relaxed)) {
                    GGML_LOG_INFO("QWEN4OP_QSA_SCAN_ALIGNED_U32_V1 queries=%d\n", queries);
                }
                launch_eighth(std::true_type{});
            } else {
                launch_eighth(std::false_type{});
            }
        } else if (quarter_warps) {
            static std::atomic_bool logged[4]{};
            if (!logged[queries-1].exchange(true, std::memory_order_relaxed)) {
                GGML_LOG_INFO("QWEN4OP_QSA_SCAN_QUARTER_WARP_V1 queries=%d warps=%d\n", queries, quarter_warps);
            }
            const dim3 quarter_grid((pools+quarter_warps*4-1)/(quarter_warps*4), grid.y);
            const dim3 quarter_block(32, quarter_warps);
            qwen4op_qsa_q4_quarter_warp<decltype(sharing)::value><<<quarter_grid,quarter_block,0,ctx.stream()>>>(
                (const char *)q->data,q->nb[1],q->nb[2],(const char *)k->data,k->nb[1],(int)k->ne[1],
                (const int32_t *)dst->src[4]->data,(const float *)dst->src[2]->data,
                (const half *)dst->src[3]->data,(float *)dst->data,pools);
        } else if (half_warp) {
            static std::atomic_bool logged[4]{};
            if (!logged[queries-1].exchange(true, std::memory_order_relaxed)) {
                GGML_LOG_INFO("QWEN4OP_QSA_SCAN_HALF_WARP_V1 queries=%d\n", queries);
            }
            const dim3 half_grid((pools+15)/16, grid.y);
            qsa_decode_q4_half_warp<decltype(sharing)::value><<<half_grid,block,0,ctx.stream()>>>(
                (const char *)q->data,q->nb[1],q->nb[2],(const char *)k->data,k->nb[1],(int)k->ne[1],
                (const int32_t *)dst->src[4]->data,(const float *)dst->src[2]->data,
                (const half *)dst->src[3]->data,(float *)dst->data,pools);
        } else if (k->type == GGML_TYPE_Q4_0) { launch(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{}, sharing); }
        else { launch(std::integral_constant<ggml_type, GGML_TYPE_F8_E4M3>{}, sharing); }
    };
    switch (sharing) {
        case 4: pick(std::integral_constant<int, 4>{}); break;
        case 3: pick(std::integral_constant<int, 3>{}); break;
        case 2: pick(std::integral_constant<int, 2>{}); break;
        default: pick(std::integral_constant<int, 1>{}); break;
    }
}

#include "graph-cuda.inc"

struct ggml_cuda_internal_op {
    const char * id;
    bool (*supported)(const ggml_tensor * op);
    void (*forward)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
};

static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {
    { "qwen4op_qsa_decode_scan_v1", qsa_decode_supported, qsa_decode_forward },
    { "qwen4op_qsa_decode_scan_shape_v1", qsa_decode_shape_supported, qsa_decode_shape_cuda },
    { "qwen4op_qsa_pool_mean_v1", qsa_pool_mean_supported, qsa_pool_mean_cuda },
    { qsa_compact_index_op, qsa_graph_indices_supported, qsa_graph_indices_cuda },
    { qsa_compact_mask_op, qsa_graph_mask_supported, qsa_graph_mask_cuda },
    { "ggml_internal_saxpy", ggml_cuda_internal_saxpy_supported, ggml_cuda_internal_saxpy },
};

static const ggml_cuda_internal_op * ggml_cuda_internal_op_find(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const ggml_cuda_internal_op & iop : ggml_cuda_internal_ops) {
        if (strcmp(iop.id, id) == 0) {
            return &iop;
        }
    }
    return nullptr;
}

bool ggml_cuda_internal_op_supported(const ggml_tensor * op) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(op);
    return iop != nullptr && iop->supported(op);
}

bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->forward(ctx, dst);
    return true;
}
