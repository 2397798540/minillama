// tests/test_cublas.cu
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>
#include <algorithm>

#define CHECK_CUDA(call)                                                                 \
    do                                                                                   \
    {                                                                                    \
        cudaError_t e = (call);                                                          \
        if (e != cudaSuccess)                                                            \
        {                                                                                \
            printf("CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
            exit(1);                                                                     \
        }                                                                                \
    } while (0)

#define CHECK_CUBLAS(call)                                                       \
    do                                                                           \
    {                                                                            \
        cublasStatus_t s = (call);                                               \
        if (s != CUBLAS_STATUS_SUCCESS)                                          \
        {                                                                        \
            printf("cuBLAS error %s:%d: code %d\n", __FILE__, __LINE__, (int)s); \
            exit(1);                                                             \
        }                                                                        \
    } while (0)

// 行主序 C = A × B，A:[M,K]  B:[K,N]  C:[M,N]
void cublas_gemm_rowmajor(cublasHandle_t handle,
                          const float *d_A, const float *d_B, float *d_C,
                          int M, int N, int K)
{
    const float alpha = 1.0f;
    const float beta = 0.0f;

    // 列主序技巧：C^T = B^T × A^T，交换 A/B 即可，无需转置数据
    CHECK_CUBLAS(cublasSgemm(handle,
                             CUBLAS_OP_N, CUBLAS_OP_N,
                             N, M, K,
                             &alpha,
                             d_B, N, // B, lda = N
                             d_A, K, // A, ldb = K
                             &beta,
                             d_C, N)); // C, ldc = N
}

int main()
{
    const int M = 4096, N = 4096, K = 4096;
    const size_t szA = (size_t)M * K * sizeof(float);
    const size_t szB = (size_t)K * N * sizeof(float);
    const size_t szC = (size_t)M * N * sizeof(float);

    // ---------- 1. Host 数据 ----------
    float *h_A = (float *)malloc(szA);
    float *h_B = (float *)malloc(szB);
    float *h_C = (float *)malloc(szC);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < (size_t)M * K; i++)
        h_A[i] = dist(rng);
    for (size_t i = 0; i < (size_t)K * N; i++)
        h_B[i] = dist(rng);

    // ---------- 2. Device 内存 ----------
    float *d_A, *d_B, *d_C;
    CHECK_CUDA(cudaMalloc(&d_A, szA));
    CHECK_CUDA(cudaMalloc(&d_B, szB));
    CHECK_CUDA(cudaMalloc(&d_C, szC));
    CHECK_CUDA(cudaMemcpy(d_A, h_A, szA, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B, szB, cudaMemcpyHostToDevice));

    // ---------- 3. cuBLAS handle ----------
    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));
    // 允许非确定性算法，性能更好（工业级默认开）
    CHECK_CUBLAS(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));

    // ---------- 4. 正确性验证：CPU 参考（抽一小块验证，全量太慢）----------
    // 验证 C[0:8, 0:8] 这 64 个元素
    bool pass = true;
    for (int i = 0; i < 8 && pass; i++)
    {
        for (int j = 0; j < 8 && pass; j++)
        {
            double ref = 0.0;
            for (int k = 0; k < K; k++)
                ref += (double)h_A[i * K + k] * h_B[k * N + j];
            float got;
            CHECK_CUDA(cudaMemcpy(&got, d_C + i * N + j, sizeof(float), cudaMemcpyDeviceToHost));
            // 先不算，下面跑完再比
        }
    }

    // ---------- 5. 预热 + Benchmark ----------
    // 预热 5 次（首次调用有 JIT 编译和 autotune 开销）
    for (int i = 0; i < 5; i++)
        cublas_gemm_rowmajor(handle, d_A, d_B, d_C, M, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    const int iters = 20;
    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < iters; i++)
        cublas_gemm_rowmajor(handle, d_A, d_B, d_C, M, N, K);
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    ms /= iters;

    double flops = 2.0 * (double)M * N * K;
    double tflops = flops / (ms / 1000.0) / 1e12;

    printf("=== cuBLAS SGEMM (fp32) ===\n");
    printf("M=%d N=%d K=%d\n", M, N, K);
    printf("time   = %.3f ms\n", ms);
    printf("TFLOPS = %.2f\n", tflops);

    // ---------- 6. 正确性复核 ----------
    CHECK_CUDA(cudaMemcpy(h_C, d_C, szC, cudaMemcpyDeviceToHost));
    float max_err = 0.0f;
    for (int i = 0; i < 16; i++)
    {
        for (int j = 0; j < 16; j++)
        {
            double ref = 0.0;
            for (int k = 0; k < K; k++)
                ref += (double)h_A[i * K + k] * h_B[k * N + j];
            max_err = std::max(max_err, std::fabs(h_C[i * N + j] - (float)ref));
        }
    }
    printf("max_err = %.6e  %s\n", max_err, max_err < 1e-2 ? "PASS" : "FAIL");

    // ---------- 7. 清理 ----------
    cublasDestroy(handle);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    free(h_A);
    free(h_B);
    free(h_C);
    return 0;
}