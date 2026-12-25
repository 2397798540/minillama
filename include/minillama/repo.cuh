#pragma once
#include "tensor.cuh"

namespace minillama
{

// 只有 nvcc 编译时才看到这段
#ifdef __CUDACC__
    __global__ void rope_fp32x4_kernel(float *x,int batch_size, int seq_len, int num_heads, int head_dim, float base);
#endif

    void rope_launch(float *qk_data, int batch_size, int seq_len, int num_heads, int head_dim, float base = 10000.0f);

} // namespace minillama