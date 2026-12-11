#include <type_traits>

static constexpr int qwen4op_concat_columns = 8192;
static constexpr int qwen4op_concat_threads = 128;

// Recurrent replay concatenates a short gathered history and a possibly padded
// live QKV view. Partition the contiguous channel axis across blocks.
static __global__ void qwen4op_concat_wide_rows_kernel(
        const char * left, const char * right, uint4 * dst,
        size_t left_stride, size_t right_stride, int left_rows) {
    constexpr int vectors = qwen4op_concat_columns * sizeof(uint32_t) / sizeof(uint4);
    const int row = blockIdx.y;
    const int vector = blockIdx.x * blockDim.x + threadIdx.x;
    const char * src = row < left_rows ? left + row * left_stride : right + (row - left_rows) * right_stride;
    dst[row * vectors + vector] = reinterpret_cast<const uint4 *>(src)[vector];
}

static bool qwen4op_concat_wide_rows(const ggml_tensor * a, const ggml_tensor * b, ggml_tensor * dst,
                                      int dim, cudaStream_t stream) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(a, b, dst, dim, stream);
    return false;
#else
    constexpr size_t row_bytes = qwen4op_concat_columns * sizeof(uint32_t);
    constexpr int vectors = row_bytes / sizeof(uint4);
    static_assert(vectors % qwen4op_concat_threads == 0);
    if (dim != 1 || dst->type != GGML_TYPE_F32 || dst->ne[0] != qwen4op_concat_columns
            || a->ne[0] != dst->ne[0] || b->ne[0] != dst->ne[0] || a->ne[1] != 3 || b->ne[1] > 8
            || b->ne[1] < 1 || dst->ne[2] != 1 || dst->ne[3] != 1 || a->ne[2] != 1 || a->ne[3] != 1
            || b->ne[2] != 1 || b->ne[3] != 1 || !ggml_is_contiguous(dst) || a->nb[0] != sizeof(uint32_t)
            || b->nb[0] != sizeof(uint32_t) || a->nb[1] < row_bytes || b->nb[1] < row_bytes
            || a->nb[1] % alignof(uint4) != 0 || b->nb[1] % alignof(uint4) != 0
            || reinterpret_cast<uintptr_t>(a->data) % alignof(uint4) != 0
            || reinterpret_cast<uintptr_t>(b->data) % alignof(uint4) != 0
            || reinterpret_cast<uintptr_t>(dst->data) % alignof(uint4) != 0) {
        return false;
    }
    if (ggml_cuda_info().devices[ggml_cuda_get_device()].cc != GGML_CUDA_CC_BLACKWELL) {
        return false;
    }
    if (ggml_is_contiguous_to_3(a) && ggml_is_contiguous_to_3(b)) {
        return false;
    }
    const dim3 blocks(vectors / qwen4op_concat_threads, dst->ne[1]);
    qwen4op_concat_wide_rows_kernel<<<blocks, qwen4op_concat_threads, 0, stream>>>(
        static_cast<const char *>(a->data), static_cast<const char *>(b->data), static_cast<uint4 *>(dst->data),
        a->nb[1], b->nb[1], a->ne[1]);
    return true;
#endif
}
