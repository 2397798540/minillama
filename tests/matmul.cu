#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cmath>

// 错误检查宏（CUDA 开发必备）
#define CHECK_CUDA(call)                                                 \
    do                                                                   \
    {                                                                    \
        cudaError_t err = call;                                          \
        if (err != cudaSuccess)                                          \
        {                                                                \
            std::cerr << "CUDA Error at " << __FILE__ << ":" << __LINE__ \
                      << " - " << cudaGetErrorString(err) << std::endl;  \
            exit(EXIT_FAILURE);                                          \
        }                                                                \
    } while (0)

// ==========================================
// 1. CUDA Kernel：GPU 上跑的函数
// ==========================================
__global__ void matmul_kernel(const float *A, const float *B, float *C,
                              int M, int N, int K)
{
    // 计算当前线程负责计算的 C 矩阵的坐标 (row, col)
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // 边界检查：防止线程数多于矩阵元素数
    if (row < M && col < K)
    {
        float sum = 0.0f;
        for (int k = 0; k < N; k++)
        {
            sum += A[row * N + k] * B[k * K + col];
        }
        // ==========================================
        // TODO: 你的任务在这里！
        // 请完成内积计算：C[row][col] = A[row][0..N-1] * B[0..N-1][col]
        // 提示：
        // 1. 需要一个 for 循环，从 0 遍历到 N
        // 2. A 是 M x N，行优先存储，索引是 row * N + k
        // 3. B 是 N x K，行优先存储，索引是 k * K + col
        // 4. 累加乘积到 sum 变量中
        // ==========================================

        // 示例（你需要替换掉这行）：
        // sum = A[row * N + 0] * B[0 * K + col];

        C[row * K + col] = sum;
    }
}

// ==========================================
// 2. Host 端封装函数：负责分配显存和启动 Kernel
// ==========================================
void matmul_gpu(const std::vector<float> &h_A, const std::vector<float> &h_B,
                std::vector<float> &h_C, int M, int N, int K)
{

    size_t size_A = M * N * sizeof(float);
    size_t size_B = N * K * sizeof(float);
    size_t size_C = M * K * sizeof(float);

    // 1. 分配显存
    float *d_A, *d_B, *d_C;
    CHECK_CUDA(cudaMalloc((void **)&d_A, size_A));
    CHECK_CUDA(cudaMalloc((void **)&d_B, size_B));
    CHECK_CUDA(cudaMalloc((void **)&d_C, size_C));

    // 2. 拷贝数据到显存
    CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), size_A, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B.data(), size_B, cudaMemcpyHostToDevice));

    // 3. 配置线程块和网格
    dim3 blockDim(16, 16); // 每个块 16x16 = 256 个线程
    dim3 gridDim((K + blockDim.x - 1) / blockDim.x,
                 (M + blockDim.y - 1) / blockDim.y);

    // 4. 启动 Kernel
    matmul_kernel<<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K);
    CHECK_CUDA(cudaGetLastError());      // 检查启动错误
    CHECK_CUDA(cudaDeviceSynchronize()); // 等待执行完成

    // 5. 拷贝结果回主机
    CHECK_CUDA(cudaMemcpy(h_C.data(), d_C, size_C, cudaMemcpyDeviceToHost));

    // 6. 释放显存
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}