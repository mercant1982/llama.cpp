static bool qwen4op_hc_up_mix_matches(const ggml_cgraph * graph, int i, int device) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(graph, i, device);
    return false;
#else
    static const bool enabled = [] {
        const char * flag = std::getenv("QWEN4OP_HC_UP_MIX");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    const auto & info = ggml_cuda_info().devices[device];
    if (!enabled || info.cc != GGML_CUDA_CC_BLACKWELL || i + 2 >= graph->n_nodes) {
        return false;
    }
    const ggml_tensor * dot = graph->nodes[i];
    const ggml_tensor * view = graph->nodes[i + 1];
    const ggml_tensor * out = graph->nodes[i + 2];
    if (dot->op != GGML_OP_MUL_MAT || view->op != GGML_OP_RESHAPE || out->op != GGML_OP_DSV4_HC_PRE ||
            view->src[0] != dot || out->src[1] != view || ggml_get_src_scale(dot, 0) ||
            ggml_get_op_params_i32(out, 1) != 1 || ggml_get_op_params_f32(out, 0) != 0.25f) {
        return false;
    }
    const ggml_tensor * w = dot->src[0];
    const ggml_tensor * lo = dot->src[1];
    const ggml_tensor * normalized = out->src[0];
    const auto matrix = [](const ggml_tensor * tensor, ggml_type type, int rows, int cols) {
        return tensor->type == type && tensor->ne[0] == rows && tensor->ne[1] == cols &&
            ggml_is_matrix(tensor) && ggml_is_contiguous(tensor);
    };
    return matrix(w, GGML_TYPE_BF16, 256, 8192) && matrix(lo, GGML_TYPE_F32, 256, 2) &&
        matrix(dot, GGML_TYPE_F32, 8192, 2) && matrix(out, GGML_TYPE_F32, 2048, 2) &&
        normalized->type == GGML_TYPE_F32 && ggml_are_same_shape(view, normalized) &&
        view->ne[0] == 2048 && view->ne[1] == 4 && view->ne[2] == 2 && view->ne[3] == 1 &&
        ggml_is_contiguous(view) && ggml_is_contiguous(normalized) &&
        ggml_cuda_should_use_mmf(w->type, info.cc, info.warp_size, w->ne, w->nb, 2, false) &&
        ggml_can_fuse_subgraph(graph, i, { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE }, { i + 2 });
#endif
}
