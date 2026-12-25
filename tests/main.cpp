#include <iostream>
#include <vector>
#include <cmath>

// 声明外部函数
void matmul_gpu(const std::vector<float> &h_A, const std::vector<float> &h_B,
                std::vector<float> &h_C, int M, int N, int K);

int main()
{
    // 测试矩阵：A(2x3) * B(3x4) = C(2x4)
    int M = 2, N = 3, K = 4;

    std::vector<float> h_A = {1, 2, 3,
                              4, 5, 6};

    std::vector<float> h_B = {1, 0, 0, 2,
                              0, 1, 0, 3,
                              0, 0, 1, 4};

    std::vector<float> h_C(M * K, 0.0f);

    // 调用 GPU 矩阵乘法
    matmul_gpu(h_A, h_B, h_C, M, N, K);

    // 打印结果
    std::cout << "Result C (2x4):" << std::endl;
    for (int i = 0; i < M; i++)
    {
        for (int j = 0; j < K; j++)
        {
            std::cout << h_C[i * K + j] << " ";
        }
        std::cout << std::endl;
    }

    // 预期结果应该是：
    // 1 2 3 20
    // 4 5 6 47

    return 0;
}