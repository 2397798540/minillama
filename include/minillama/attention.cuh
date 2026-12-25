#pragma once
#include "tensor.cuh"
#include <cuda_runtime.h>

namespace minillama
{
    // 只有 nvcc 编译时才看到这段
#ifdef __CUDACC__
    __global__ void scale_mask_kernel(float *scores, int seq_len, float scale);
#endif

    /**
     * @brief 标准多头注意力前向传播
     */
    void attention_forward(
        const Tensor &x,
        const Tensor &wq, const Tensor &wk, const Tensor &wv, const Tensor &wo,
        Tensor &out,
        int num_heads
        // cudaStream_t stream = 0
    );

} // namespace minillama