#include "minillama/gemm.cuh"
#include <cuda_runtime.h>
#include <cublas.h>
#include <random>
#include <cmath>
using namespace minillama;
int main()
{

    int M = 1024;
    int N = 1024;
    int K = 1024;

    std::cout << "=== LayerNorm Test Start ===" << std::endl;

    Tensor C({M, N}), C_ref({M, N});
    // 1. 准备 Host 端数据
    std::vector<float> h_A(M * K);
    std::vector<float> h_B(K * N);

    for (int i = 0; i < M * K; ++i)
    {
        h_A[i] = static_cast<float>(i % 10) + 1.0f;
    }
    for (int i = 0; i < K * N; ++i)
    {
        h_B[i] = static_cast<float>(i * 2 % 10) + 1.0f;
    }

    Tensor A({M, K}, h_A, Device::GPU);
    Tensor B({K, N}, h_B, Device::GPU);

    // 用 CUDA Event 精确计时，跑 20 次取平均
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int i = 0; i < 20; i++)
        gemm(A, B, C);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    ms /= 20;

    double flops = 2.0 * M * N * K; // 乘加算 2 次
    double tflops = flops / (ms / 1000.0) / 1e12;
    printf("time=%.3f ms  %.2f TFLOPS\n", ms, tflops);

    return 0;
}