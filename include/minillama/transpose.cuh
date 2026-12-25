#pragma once
#include "tensor.cuh"

namespace minillama
{

// 只有 nvcc 编译时才看到这段
#ifdef __CUDACC__
    __global__ void transpose_kernel(const float *__restrict__ in,
                                     float *__restrict__ out,
                                     int rows, int cols);
#endif

    void transpose(const Tensor &in, Tensor &out);

} // namespace minillama