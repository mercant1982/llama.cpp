static bool qsa_decode_shape_supported(const ggml_tensor * dst) {
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * w = dst->src[2];
    const auto * shape = dst->src[3];
    if (!q || !k || !w || !shape || dst->src[4] || dst->src[5]) {
        return false;
    }

    const int64_t n = q->ne[2], p = dst->ne[0];
    return n >= 1 && n <= 4 && p >= 65000 && p <= k->ne[1] && p < INT_MAX && k->ne[1] < INT_MAX &&
           q->type == GGML_TYPE_F32 && q->ne[0] == 128 && q->ne[1] == 4 && q->ne[3] == 1 &&
           q->nb[0] == sizeof(float) && q->nb[1] % 16 == 0 && q->nb[2] % 16 == 0 &&
           k->type == GGML_TYPE_Q4_0 && k->ne[0] == 128 && ggml_is_matrix(k) &&
           ggml_is_contiguous_rows(k) && k->nb[1] == ggml_row_size(k->type, 128) &&
           shape->type == GGML_TYPE_I32 && shape->ne[0] == qsa_descriptor_cells &&
           ggml_is_vector(shape) && ggml_is_contiguous(shape) &&
           w->type == GGML_TYPE_F32 && w->ne[0] == 4 && w->ne[1] == n && ggml_is_matrix(w) && ggml_is_contiguous(w) &&
           dst->type == GGML_TYPE_F32 && dst->ne[1] == n && ggml_is_matrix(dst) && ggml_is_contiguous(dst);
}

static void qsa_decode_shape_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(qsa_decode_shape_supported(dst));
    const auto * q = dst->src[0], * k = dst->src[1];
    constexpr int warps = 8;
    const int pools = dst->ne[0], queries = dst->ne[1];
    const dim3 grid((pools + warps * 8 - 1) / (warps * 8)), block(32, warps);
    static const bool logged = [] { GGML_LOG_INFO("QWEN4OP_QSA_SCAN_SHAPE_V1 active\n"); return true; }();
    (void) logged;
    const auto launch = [&](auto sharing) {
        qwen4op_qsa_q4_eighth_warp<decltype(sharing)::value, false, true><<<grid,block,0,ctx.stream()>>>(
            static_cast<const char *>(q->data), q->nb[1], q->nb[2], static_cast<const char *>(k->data), k->nb[1],
            k->ne[1], nullptr, static_cast<const float *>(dst->src[2]->data), nullptr,
            static_cast<float *>(dst->data), pools, static_cast<const qsa_compact_pools *>(dst->src[3]->data));
    };
    switch (queries) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        default: GGML_ABORT("QSA descriptor scan needs one to four positions");
    }
}
