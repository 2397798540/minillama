#pragma once
#include "tensor.cuh"

namespace minillama
{

// 只有 nvcc 编译时才看到这段
#ifdef __CUDACC__
    __global__ void matmul_kernel(const float *A, const float *B, float *C,
                                  int M, int N, int K);
    __global__ void rmsnorm_kernel(const float *x, const float *w,
                                   float *y, int rows, int cols, float eps);
    __global__ void silu_kernel(const float *x, float *y, int n);
    __global__ void add_kernel(const float *a, const float *b, float *c, int n);
#endif

    Tensor matmul(const Tensor &A, const Tensor &B);

    void rmsnorm(const Tensor &x, const Tensor &w, Tensor &y, float eps=1e-5f);

    void silu(const Tensor &x, Tensor &y);

    void residual_add(const Tensor &a, const Tensor &b, Tensor &c);

} // namespace minillama