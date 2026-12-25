#pragma once
#include "tensor.cuh"

namespace minillama
{

// 只有 nvcc 编译时才看到这段
#ifdef __CUDACC__
    __global__ void gemm_tiled_kernel(const float *__restrict__ A,
                                      const float *__restrict__ B,
                                      float *__restrict__ C,
                                      int M, int N, int K, float alpha, float beta);
#endif

    void launch_gemm(const float *d_A, const float *d_B, float *d_C,
                     int M, int N, int K, bool trans_a, bool trans_b, float alpha, float beta);

} // namespace minillama