#pragma once
#include "tensor.cuh"

namespace minillama
{

// 只有 nvcc 编译时才看到这段
#ifdef __CUDACC__
   __global__ void layernorm_kernel(
        const float *__restrict__ input,
        const float *__restrict__ weight,
        float *__restrict__ output,
        int dim, float eps);
#endif

    void layernorm_forward(
        const Tensor &input,
        const Tensor &weight,
        Tensor &output,
        float eps=1e-6f);

} // namespace minillama