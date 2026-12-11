// Q2_K down at K=512 uses two blocks and eight active lanes per block.
// The upper half of the usual warp has no products at this K.
template <int rows_per_block>
static __global__ void qwen4op_q2_down_subwarp(
        const void * __restrict__ vx, const void * __restrict__ vy, const int32_t * __restrict__ ids,
        float * __restrict__ dst, const uint3 nchannels_y, const uint32_t stride_row_x,
        const uint32_t stride_col_y, const uint32_t stride_col_dst, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint32_t ids_stride) {
    static_assert(QI2_K / VDR_Q2_K_Q8_1_MMVQ == 8);
    static_assert(512 / QK_K == 2 && rows_per_block % 2 == 0);
    constexpr int lanes_per_block = QI2_K / VDR_Q2_K_Q8_1_MMVQ;
    constexpr int half_warp = 16;
    const uint32_t lane = threadIdx.x % half_warp;
    const uint32_t group = threadIdx.x / half_warp;
    const uint32_t token = threadIdx.y;
    const uint32_t expert_rank = blockIdx.y;
    const uint32_t kbx = lane / lanes_per_block;
    const uint32_t kqs = VDR_Q2_K_Q8_1_MMVQ * (lane % lanes_per_block);
    ggml_cuda_pdl_sync();
    const uint32_t expert = ids[expert_rank + token * ids_stride];
    const uint32_t input_channel = fastmodulo(expert_rank, nchannels_y);
    const auto * y = static_cast<const block_q8_1 *>(vy) + input_channel * stride_channel_y
        + token * stride_col_y + kbx * (QK_K / QK8_1);
    const uint32_t row0 = rows_per_block * blockIdx.x;
    const uint32_t x0 = expert * stride_channel_x + row0 * stride_row_x + kbx;
    float * out = dst + expert_rank * stride_channel_dst + token * stride_col_dst + row0;

    float sum[rows_per_block / 2];
#pragma unroll
    for (int i = 0; i < rows_per_block / 2; ++i) {
        const uint32_t row = 2 * i + group;
        const float dot = vec_dot_q2_K_q8_1(vx, y, x0 + row * stride_row_x, kqs);
        // The native accumulator starts at zero and the XOR-16 partner
        // contributes zero for this exact input width.
        sum[i] = __fadd_rn(__fadd_rn(0.0f, dot), 0.0f);
    }

    ggml_cuda_pdl_lc();
#pragma unroll
    for (int i = 0; i < rows_per_block / 2; ++i) {
        const float value = warp_reduce_sum<half_warp>(sum[i]);
        const uint32_t row = 2 * i + group;
        if (lane == row) {
            out[row] = value;
        }
    }
}
