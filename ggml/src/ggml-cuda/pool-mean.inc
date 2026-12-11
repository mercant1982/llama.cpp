static bool qsa_pool_mean_supported(const ggml_tensor * dst) {
    const auto * raw = dst->src[0];
    const auto * ids = dst->src[1];
    if (!raw || !ids || dst->src[2] || raw->type != GGML_TYPE_Q4_0) {
        return false;
    }

    return ggml_is_matrix(raw) && ggml_is_contiguous_rows(raw) && raw->ne[0] == 128 &&
           (raw->nb[1] == ggml_row_size(raw->type, 128) || raw->nb[1] == ggml_row_size(raw->type, 256)) &&
           ids->type == GGML_TYPE_I32 && ids->ne[0] == 4 && ggml_is_matrix(ids) && ggml_is_contiguous(ids) &&
           ids->ne[1] >= 1 && ids->ne[1] <= 16 &&
           dst->type == GGML_TYPE_F32 && dst->ne[0] == 128 && dst->ne[1] == ids->ne[1] &&
           ggml_is_matrix(dst) && ggml_is_contiguous(dst);
}

static __global__ void qsa_pool_mean_kernel(const char * raw, size_t stride, const int32_t * ids, float * result) {
    constexpr int width = 128;
    const int pool = blockIdx.x;
    const int i = threadIdx.x;
    ids += 4 * pool;

    float sum = qsa_key<GGML_TYPE_Q4_0>(raw + static_cast<size_t>(ids[0]) * stride, i);
    sum = __fadd_rn(sum, qsa_key<GGML_TYPE_Q4_0>(raw + static_cast<size_t>(ids[1]) * stride, i));
    sum = __fadd_rn(sum, qsa_key<GGML_TYPE_Q4_0>(raw + static_cast<size_t>(ids[2]) * stride, i));
    sum = __fadd_rn(sum, qsa_key<GGML_TYPE_Q4_0>(raw + static_cast<size_t>(ids[3]) * stride, i));

    // Match GGML's scale CUDA operation, including its +0 bias.
    result[pool * width + i] = __fmaf_rn(sum, 0.25f, 0.0f);
}

static void qsa_pool_mean_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(qsa_pool_mean_supported(dst));
    const auto * raw = dst->src[0];
    const auto * ids = dst->src[1];
    static const bool logged = [] { GGML_LOG_INFO("QWEN4OP_QSA_FUSED_POOL_MEAN v1\n"); return true; }();
    (void) logged;
    qsa_pool_mean_kernel<<<dst->ne[1], 128, 0, ctx.stream()>>>(
        static_cast<const char *>(raw->data), raw->nb[1], static_cast<const int32_t *>(ids->data),
        static_cast<float *>(dst->data));
}
