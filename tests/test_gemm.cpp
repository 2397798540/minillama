#include "minillama/gemm.cuh"
#include <random>
#include <cmath>
using namespace minillama;
int main()
{

    int M = 1;
    int N = 64;
    int K = 4096;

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

    // ... 填充 A、B 的 host 数据

    // 2. CPU 参考实现（用 double 累加，避免误差累积）
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++)
        {
            double acc = 0.0;
            for (int k = 0; k < K; k++)
                acc += A.data()[i * K + k] * B.data()[k * N + j];
            C_ref.data()[i * N + j] = (float)acc;
        }

    // 3. 跑 GPU kernel
    gemm(A, B, C);

    // 4. 逐元素对比
    float max_err = 0.0f;
    for (int i = 0; i < M * N; i++)
        max_err = std::fmaxf(max_err, std::abs(C.data()[i] - C_ref.data()[i]));

    printf("M=%d N=%d K=%d  max_err=%.6e  %s\n",
           M, N, K, max_err, max_err < 1e-3 ? "PASS" : "FAIL");

    return 0;
}