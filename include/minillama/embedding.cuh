#pragma once
#include "tensor.cuh"
#include "inputs.cuh"

namespace minillama
{

// 只有 nvcc 编译时才看到这段
#ifdef __CUDACC__
     __global__ void embedding_kernel(
        const int *__restrict__ token_ids,
        const float *__restrict__ weight,
        float *__restrict__ output,
        int dim);
#endif

    void embedding_forward(
        const Inputs &token_ids,
        const Tensor &weight,
        Tensor &output);

} // namespace minillama