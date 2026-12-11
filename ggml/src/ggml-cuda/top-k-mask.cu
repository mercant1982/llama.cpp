#include <cstdlib>
#include <cstring>
#include "top-k-mask.cuh"
#include "convert.cuh"

#define CUDA_TOP_K_MASK_BLOCK_SIZE 512

// one block per row: fill the row with -inf, then copy the mask cells of the live picks and the extra cells
template <typename T>
static __global__ void top_k_mask_kernel(
        const T * mask, const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_kv, const int64_t ne1, const int64_t ne2,
        const int64_t m1, const int64_t m2, const int64_t m3,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sm1, const int64_t sm2, const int64_t sm3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3,
        const bool vec) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    const T       * mask_row  = mask  + (i1 % m1)*sm1 + (i2 % m2)*sm2 + (i3 % m3)*sm3;
    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    const T ninf = ggml_cuda_cast<T>(-INFINITY);
    if (vec) {
        constexpr int nv = sizeof(int4)/sizeof(T);
        T fill[nv];
#pragma unroll
        for (int j = 0; j < nv; ++j) {
            fill[j] = ninf;
        }
        const int4 fill4 = *(const int4 *) fill;
        for (int64_t i = threadIdx.x; i < n_kv/nv; i += blockDim.x) {
            ((int4 *) dst_row)[i] = fill4;
        }
    } else {
        for (int64_t i = threadIdx.x; i < n_kv; i += blockDim.x) {
            dst_row[i] = ninf;
        }
    }

    __syncthreads();

    // one thread per pick or extra cell; cells kept twice get the same value
    for (int64_t i = threadIdx.x; i < n_top + n_extra; i += blockDim.x) {
        if (i >= n_top) {
            const int32_t c = extra[(i - n_top)*se0 + i1*se1 + i2*se2 + i3*se3];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
            continue;
        }

        const int32_t p = top_k_row[i*sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        if (!blocks) {
            if (p < n_kv) {
                dst_row[p] = mask_row[p];
            }
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[k*sb0 + p*sb1];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
        }
    }
}

template <typename T>
static void top_k_mask_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    const int64_t n_kv = mask->ne[0];

    GGML_ASSERT(dst->nb[0] == sizeof(T) && mask->nb[0] == sizeof(T));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0 && mask->nb[1] % sizeof(T) == 0);

    // 16-byte stores need every dst row aligned
    const bool vec = (n_kv*sizeof(T)) % sizeof(int4) == 0 &&
        dst->nb[1] % sizeof(int4) == 0 && dst->nb[2] % sizeof(int4) == 0 && dst->nb[3] % sizeof(int4) == 0 &&
        (uintptr_t) dst->data % sizeof(int4) == 0;

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst), 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_mask_kernel<T>, launch_params,
            (const T *) mask->data, (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_kv, dst->ne[1], dst->ne[2],
            mask->ne[1], mask->ne[2], mask->ne[3],
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            mask->nb[1]/sizeof(T), mask->nb[2]/sizeof(T), mask->nb[3]/sizeof(T),
            dst->nb[1]/sizeof(T),  dst->nb[2]/sizeof(T),  dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0,
            vec);
}

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            top_k_mask_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_mask_cuda<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

// one thread per list entry, blockIdx.x is the row: the cell of a live pick or an extra cell, else -1
template <typename T>
static __global__ void top_k_rows_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_res, const int64_t ne1, const int64_t ne2, const int32_t n_kv,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    const int64_t e = int64_t(blockIdx.y)*blockDim.x + threadIdx.x;
    if (e < n_res) {
        int32_t c = -1;
        if (e < n_top*n_blk) {
            const int32_t p = top_k_row[(e / n_blk)*sk0];
            bool live = p >= 0 && p < n_pick;
            if (live && score) {
                live = score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY;
            }
            if (live) {
                c = blocks ? blocks[(e % n_blk)*sb0 + p*sb1] : p;
            }
        } else if (e < n_top*n_blk + n_extra) {
            c = extra[(e - n_top*n_blk)*se0 + i1*se1 + i2*se2 + i3*se3];
        }
        if (c < 0 || c >= n_kv) {
            c = -1;
        }

        if constexpr (std::is_same_v<T, int32_t>) {
            dst_row[e] = c;
        } else {
            dst_row[e] = ggml_cuda_cast<T>(c >= 0 ? 0.0f : -INFINITY);
        }
    }
}

// one block per group of n_group rows: mark the rows in which each pick is live, then list the marked picks in pick order
// the rows past ne1 that complete the last group have no picks and no extra cells
template <typename T, int block_size>
static __global__ void top_k_rows_grouped_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst, uint32_t * rows_of_all,
        const int64_t n_res, const int64_t ne1, const int64_t n_grp1, const int64_t ne2, const int32_t n_kv, const int n_group,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_lc();

    const int64_t ig = blockIdx.x;
    const int64_t g  = ig % n_grp1;
    const int64_t i2 = (ig / n_grp1) % ne2;
    const int64_t i3 = ig / (n_grp1*ne2);

    uint32_t * rows_of = rows_of_all + ig*n_pick;

    // the list stores the cell once, the mask stores each row's visibility of it
    auto emit = [&](const int64_t e, int32_t c, const uint32_t rows) {
        c = c >= 0 && c < n_kv ? c : -1;
        if constexpr (std::is_same_v<T, int32_t>) {
            dst[g*sd1 + i2*sd2 + i3*sd3 + e] = c;
        } else {
            for (int j = 0; j < n_group; ++j) {
                dst[(g*n_group + j)*sd1 + i2*sd2 + i3*sd3 + e] = ggml_cuda_cast<T>(c >= 0 && ((rows >> j) & 1) ? 0.0f : -INFINITY);
            }
        }
    };

    ggml_cuda_pdl_sync();

    for (int64_t p = threadIdx.x; p < n_pick; p += block_size) {
        rows_of[p] = 0;
    }
    __syncthreads();

    for (int64_t k = threadIdx.x; k < n_group*n_top; k += block_size) {
        const int     j  = k / n_top;
        const int64_t i1 = g*n_group + j;
        if (i1 >= ne1) {
            break;
        }
        const int32_t p  = top_k[(k % n_top)*sk0 + i1*sk1 + i2*sk2 + i3*sk3];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        atomicOr(rows_of + p, 1u << j);
    }
    __syncthreads();

    // compact the marked picks: block-wide exclusive count per chunk of block_size picks
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_warps   = block_size / warp_size;
    using lane_mask_t = std::conditional_t<warp_size == 64, uint64_t, uint32_t>;
    constexpr uint64_t ballot_mask = ~(lane_mask_t) 0;
    const auto popc = [](const lane_mask_t mask) {
        if constexpr (warp_size == 64) {
            return __popcll(mask);
        } else {
            return __popc(mask);
        }
    };
    __shared__ int warp_count[n_warps];
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;

    int64_t n_listed = 0;
    for (int64_t p0 = 0; p0 < n_pick; p0 += block_size) {
        const int64_t  p    = p0 + threadIdx.x;
        const uint32_t rows = p < n_pick ? rows_of[p] : 0;

        const lane_mask_t ballot = (lane_mask_t) ggml_cuda_ballot(rows != 0, ballot_mask);
        if (lane == 0) {
            warp_count[warp] = popc(ballot);
        }
        __syncthreads();
        int before = 0;
        int total  = 0;
        for (int w = 0; w < n_warps; ++w) {
            before += w < warp ? warp_count[w] : 0;
            total  += warp_count[w];
        }
        __syncthreads();

        if (rows != 0) {
            const int64_t e0 = (n_listed + before + popc(ballot & (((lane_mask_t) 1 << lane) - 1)))*n_blk;
            for (int64_t i = 0; i < n_blk; ++i) {
                emit(e0 + i, blocks ? blocks[i*sb0 + p*sb1] : (int32_t) p, rows);
            }
        }
        n_listed += total;
    }

    // each row's own extra cells, then the padding
    const int64_t e_extra = n_listed*n_blk;
    for (int64_t k = threadIdx.x; k < n_group*n_extra; k += block_size) {
        const int     j  = k / n_extra;
        const int64_t i1 = g*n_group + j;
        emit(e_extra + k, i1 < ne1 ? extra[(k % n_extra)*se0 + i1*se1 + i2*se2 + i3*se3] : -1, 1u << j);
    }
    for (int64_t e = e_extra + n_group*n_extra + threadIdx.x; e < n_res; e += block_size) {
        emit(e, -1, 0);
    }
}

#if defined(GGML_CUDA_USE_CUB) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>

// A group has at most 4096 selections. Sort that list instead of sweeping all context pools.
template <typename T>
static __global__ void qwen4op_qsa_sparse_union(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        int n_res, int n_tokens, int n_kv, int n_pick,
        size_t sd1, size_t sk1, size_t ss1, size_t sb1, size_t se1) {
    constexpr int threads = 256;
    constexpr int per_thread = 16;
    constexpr int queries = 8;
    constexpr int top = 512;
    constexpr int capacity = queries * top;
    constexpr uint32_t invalid = (1u << 22) - 1;
    using Sort = cub::BlockRadixSort<uint32_t, threads, per_thread>;
    using Scan = cub::BlockScan<int, threads>;
    __shared__ union {
        typename Sort::TempStorage sort;
        typename Scan::TempStorage scan;
    } scratch;
    __shared__ uint32_t shared_keys[capacity];

    ggml_cuda_pdl_lc();
    const int group = blockIdx.x;
    const int first = group * queries;
    ggml_cuda_pdl_sync();

    uint32_t keys[per_thread];
    // Load in stripes so each warp reads a contiguous row of top-k IDs.
    for (int i = 0; i < per_thread; ++i) {
        const int k = i * threads + threadIdx.x;
        const int j = k / top;
        uint32_t key = invalid;
        if (first + j < n_tokens) {
            const int32_t pick = top_k[(first + j) * sk1 + k % top];
            if (pick >= 0 && pick < n_pick && score[(first + j) * ss1 + pick] > -INFINITY) {
                key = (uint32_t(pick) << 3) | j;
            }
        }
        keys[i] = key;
    }
    Sort(scratch.sort).Sort(keys, 0, 22);
    __syncthreads();
    for (int i = 0; i < per_thread; ++i) {
        shared_keys[threadIdx.x * per_thread + i] = keys[i];
    }
    __syncthreads();

    int leaders[per_thread];
    int ranks[per_thread];
    for (int i = 0; i < per_thread; ++i) {
        const int k = threadIdx.x * per_thread + i;
        leaders[i] = keys[i] != invalid && (k == 0 || (shared_keys[k - 1] >> 3) != (keys[i] >> 3));
    }
    int unique;
    Scan(scratch.scan).ExclusiveSum(leaders, ranks, unique);

    const auto emit = [&](int e, int32_t cell, uint32_t mask) {
        cell = cell >= 0 && cell < n_kv ? cell : -1;
        if constexpr (std::is_same_v<T, int32_t>) {
            dst[group * sd1 + e] = cell;
        } else {
            for (int j = 0; j < queries; ++j) {
                dst[(first + j) * sd1 + e] =
                    ggml_cuda_cast<T>(cell >= 0 && ((mask >> j) & 1u) ? 0.0f : -INFINITY);
            }
        }
    };
    for (int i = 0; i < per_thread; ++i) {
        if (!leaders[i]) {
            continue;
        }
        const uint32_t pick = keys[i] >> 3;
        uint32_t mask = 0;
        for (int k = threadIdx.x * per_thread + i; k < capacity && (shared_keys[k] >> 3) == pick; ++k) {
            mask |= 1u << (shared_keys[k] & 7);
        }
        for (int offset = 0; offset < 4; ++offset) {
            emit(ranks[i] * 4 + offset, blocks[pick * sb1 + offset], mask);
        }
    }
    for (int k = threadIdx.x; k < 3 * queries; k += threads) {
        const int j = k / 3;
        emit(unique * 4 + k, first + j < n_tokens ? extra[(first + j) * se1 + k % 3] : -1, 1u << j);
    }
    for (int e = unique * 4 + 3 * queries + threadIdx.x; e < n_res; e += threads) {
        emit(e, -1, 0);
    }
}
#endif

template <typename T>
static void top_k_rows_grouped_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    const int32_t n_kv    = ggml_get_op_params_i32(dst, 0);
    const int     n_group = ggml_get_op_params_i32(dst, 1);
    const int64_t n_res   = dst->ne[0];
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_grp1  = (top_k->ne[1] + n_group - 1)/n_group;
    const int64_t n_groups = n_grp1*top_k->ne[2]*top_k->ne[3];

    GGML_ASSERT(dst->nb[0] == sizeof(T));
    GGML_ASSERT(n_groups <= INT_MAX);

#if defined(GGML_CUDA_USE_CUB) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static const bool sparse_union = [] {
        const char * flag = std::getenv("QWEN4OP_QSA_SPARSE_UNION");
        return flag && flag[0] == '1' && flag[1] == '\0';
    }();
    if (sparse_union && blocks && score && extra && n_group == 8 &&
            n_pick >= 16384 && n_pick <= 262144 && n_res <= INT_MAX && top_k->ne[1] <= INT_MAX &&
            top_k->ne[0] == 512 && top_k->ne[2] == 1 && top_k->ne[3] == 1 &&
            blocks->ne[0] == 4 && extra->ne[0] == 3 &&
            top_k->nb[0] == sizeof(int32_t) && blocks->nb[0] == sizeof(int32_t) &&
            extra->nb[0] == sizeof(int32_t) && score->nb[0] == sizeof(float)) {
        const auto launch = ggml_cuda_kernel_launch_params(dim3(n_groups), dim3(256), 0, ctx.stream());
        ggml_cuda_kernel_launch(qwen4op_qsa_sparse_union<T>, launch,
            (const int32_t *) top_k->data, (const float *) score->data,
            (const int32_t *) blocks->data, (const int32_t *) extra->data, (T *) dst->data,
            int(n_res), int(top_k->ne[1]), n_kv, int(n_pick), dst->nb[1] / sizeof(T),
            top_k->nb[1] / sizeof(int32_t), score->nb[1] / sizeof(float),
            blocks->nb[1] / sizeof(int32_t), extra->nb[1] / sizeof(int32_t));
        return;
    }
#endif

    ggml_cuda_pool_alloc<uint32_t> rows_of(ctx.pool(), n_groups*n_pick);

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(n_groups, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_rows_grouped_kernel<T, CUDA_TOP_K_MASK_BLOCK_SIZE>, launch_params,
            (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data, rows_of.get(),
            n_res, top_k->ne[1], n_grp1, top_k->ne[2], n_kv, n_group,
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
}

#if defined(GGML_CUDA_USE_CUB) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cub/block/block_radix_sort.cuh>

template <typename T, int top>
static __global__ void qwen4op_qsa_canonical_rows(
        const int32_t * picks, const float * score, const int32_t * blocks,
        const int32_t * extra, T * dst, int n_pick, int n_kv, int n_res,
        size_t sk1, size_t ss1, size_t sb1, size_t se1, size_t sd1, int invalid, int bits) {
    constexpr int threads = 128;
    constexpr int per_thread = top / threads;
    using sorter = cub::BlockRadixSort<int32_t, threads, per_thread>;
    __shared__ typename sorter::TempStorage storage;

    ggml_cuda_pdl_lc();
    const int row = blockIdx.x;
    ggml_cuda_pdl_sync();

    int32_t keys[per_thread];
    for (int i = 0; i < per_thread; ++i) {
        const int pick = picks[row * sk1 + i * threads + threadIdx.x];
        keys[i] = pick >= 0 && pick < n_pick && score[row * ss1 + pick] > -INFINITY ? pick : invalid;
    }

    // Only the ID order changes. Invalid or invisible picks sort behind the selected pools.
    sorter(storage).SortBlockedToStriped(keys, 0, bits);
    const auto emit = [&](int offset, int32_t value) {
        const int32_t cell = value >= 0 && value < n_kv ? value : -1;
        if constexpr (std::is_same_v<T, int32_t>) {
            dst[row * sd1 + offset] = cell;
        } else {
            dst[row * sd1 + offset] = ggml_cuda_cast<T>(cell >= 0 ? 0.0f : -INFINITY);
        }
    };
    for (int i = 0; i < per_thread; ++i) {
        const int index = i * threads + threadIdx.x;
        const int32_t key = keys[i];
        for (int j = 0; j < 4; ++j) {
            emit(index * 4 + j, key != invalid ? blocks[key * sb1 + j] : -1);
        }
    }
    for (int e = threadIdx.x; e < n_res - top * 4; e += threads) {
        emit(top * 4 + e, e < 3 ? extra[row * se1 + e] : -1);
    }
}
#endif

template <typename T>
static void top_k_rows_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    if (ggml_get_op_params_i32(dst, 1) > 1) {
        top_k_rows_grouped_cuda<T>(ctx, dst);
        return;
    }

    const int32_t n_kv  = ggml_get_op_params_i32(dst, 0);
    const int64_t n_res = dst->ne[0];

    GGML_ASSERT(dst->nb[0] == sizeof(T));

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

#if defined(GGML_CUDA_USE_CUB) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static const bool canonical = [] {
        const char * flag = std::getenv("QWEN4OP_QSA_CANONICAL_ROWS");
        return flag && flag[0] == '1' && flag[1] == '\0';
    }();
    constexpr char prefix[] = "indexer_top_k-";
    const bool indexer = std::strncmp(top_k->name, prefix, sizeof(prefix) - 1) == 0;
    const int64_t n_top = top_k->ne[0];
    const int64_t queries = top_k->ne[1];
    if (canonical && indexer && blocks && score && extra && (n_top == 256 || n_top == 512) &&
            queries > 0 && queries <= 16 && n_pick <= (1 << 18) && n_pick >= n_top &&
            n_res >= 4 * n_top + 3 && n_res <= 4 * n_top + 512 &&
            blocks->ne[0] == 4 && extra->ne[0] == 3 && extra->ne[1] == queries &&
            score->ne[0] == n_pick && score->ne[1] == queries && dst->ne[1] == queries &&
            ggml_is_matrix(top_k) && ggml_is_matrix(score) && ggml_is_matrix(blocks) &&
            ggml_is_matrix(extra) && ggml_is_matrix(dst) &&
            top_k->nb[0] == si && score->nb[0] == sf && blocks->nb[0] == si && extra->nb[0] == si) {
        static const bool reported = [] {
            GGML_LOG_INFO("QWEN4OP_QSA_CANONICAL_ROWS_V1\n");
            return true;
        }();
        (void) reported;
        static const bool bounded = [] {
            const char * flag = std::getenv("QWEN4OP_QSA_CANONICAL_BOUNDED");
            return flag && flag[0] == '1' && flag[1] == '\0';
        }();
        const int invalid = bounded ? int(n_pick) : 1 << 18;
        int bits = 1;
        for (int value = invalid; value > 1; value >>= 1) {
            ++bits;
        }
        const auto params = ggml_cuda_kernel_launch_params(dim3(queries), dim3(128), 0, ctx.stream());
        const auto launch = [&](auto width) {
            ggml_cuda_kernel_launch(qwen4op_qsa_canonical_rows<T, decltype(width)::value>, params,
                    (const int32_t *) top_k->data, (const float *) score->data,
                    (const int32_t *) blocks->data, (const int32_t *) extra->data, (T *) dst->data,
                    int(n_pick), n_kv, int(n_res), top_k->nb[1]/si, score->nb[1]/sf,
                    blocks->nb[1]/si, extra->nb[1]/si, dst->nb[1]/sizeof(T), invalid, bits);
        };
        if (n_top == 512) {
            launch(std::integral_constant<int, 512>{});
        } else {
            launch(std::integral_constant<int, 256>{});
        }
        return;
    }
#endif

    const int block_size = 256;

    GGML_ASSERT((n_res + block_size - 1)/block_size <= 65535);
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst), (n_res + block_size - 1)/block_size, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_rows_kernel<T>, launch_params,
            (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_res, dst->ne[1], dst->ne[2], n_kv,
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
}

void ggml_cuda_op_top_k_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_I32:
            top_k_rows_cuda<int32_t>(ctx, dst);
            break;
        case GGML_TYPE_F16:
            top_k_rows_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_rows_cuda<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}
