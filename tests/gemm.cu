#include <cuda_runtime.h>
#include "minillama/gemm.cuh"

namespace minillama
{

    // 定义分块大小，32x32 是最通用且高效的配置
    constexpr int TILE_SIZE = 32;

    __global__ void gemm_tiled_kernel(
        const float *__restrict__ A,
        const float *__restrict__ B,
        float *__restrict__ C,
        int M, int N, int K)
    {
        // 1. 在 Shared Memory 中分配 A 和 B 的 Tile
        __shared__ float tileA[TILE_SIZE][TILE_SIZE];
        __shared__ float tileB[TILE_SIZE][TILE_SIZE + 1];

        // 2. 计算当前线程负责计算 C 中的哪个元素
        int row = blockIdx.y * TILE_SIZE + threadIdx.y;
        int col = blockIdx.x * TILE_SIZE + threadIdx.x;

        // 累加器，保存在寄存器中
        float sum = 0.0f;

        // 3. 沿着 K 维度进行分块迭代
        int numTiles = (K + TILE_SIZE - 1) / TILE_SIZE;

        for (int t = 0; t < numTiles; ++t)
        {
            // 4. 协作加载 A 的 Tile 到 Shared Memory
            // 注意：这里要处理边界越界的情况，越界处补 0
            int a_col = t * TILE_SIZE + threadIdx.x;
            if (row < M && a_col < K)
            {
                tileA[threadIdx.y][threadIdx.x] = A[row * K + a_col];
            }
            else
            {
                tileA[threadIdx.y][threadIdx.x] = 0.0f;
            }

            // 5. 协作加载 B 的 Tile 到 Shared Memory
            int b_row = t * TILE_SIZE + threadIdx.y;
            if (b_row < K && col < N)
            {
                tileB[threadIdx.y][threadIdx.x] = B[b_row * N + col];
            }
            else
            {
                tileB[threadIdx.y][threadIdx.x] = 0.0f;
            }

            // 6. 同步：确保 Block 内所有线程都完成了数据搬运
            __syncthreads();

// 7. 在 Shared Memory 上执行点积计算
// #pragma unroll 告诉编译器展开循环，提升指令级并行度
#pragma unroll
            for (int k = 0; k < TILE_SIZE; ++k)
            {
                sum += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];
            }

            // 8. 同步：确保所有线程都计算完了当前 Tile，才能覆盖 Shared Memory
            __syncthreads();
        }

        // 9. 将最终结果写回 Global Memory
        if (row < M && col < N)
        {
            C[row * N + col] = sum;
        }
    }

    // Host 端封装
    void gemm(const Tensor &A, const Tensor &B, Tensor &C)
    {
        // 假设 A 是 [M, K]，B 是 [K, N]
        int M = A.shape()[0];
        int K = A.shape()[1];
        int N = B.shape()[1];

        // 配置线程块和网格大小
        dim3 blockSize(TILE_SIZE, TILE_SIZE); // 每个 Block 256 个线程
        dim3 gridSize((N + TILE_SIZE - 1) / TILE_SIZE, (M + TILE_SIZE - 1) / TILE_SIZE);

        // 启动 Kernel
        gemm_tiled_kernel<<<gridSize, blockSize>>>(
            A.gpu_data(), B.gpu_data(), C.gpu_data(), M, N, K);

        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
    }

} // namespace minillama