#pragma once
#include "tensor.cuh"

namespace minillama
{

// 只有 nvcc 编译时才看到这段
#ifdef __CUDACC__
    __global__ void softmax_kernel(const float *input, float *output,
                                   int rows, int cols);
#endif

    void softmax_launch(const float *input, float *output,
                        int rows, int cols);

} // namespace minillama