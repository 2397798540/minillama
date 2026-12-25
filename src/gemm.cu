#include <cuda_runtime.h>
#include <iostream>
#include "minillama/gemm.cuh"

namespace minillama
{
#define TILE_SIZE 16

    // 模板参数：TRANS_A, TRANS_B
    // TRANS_A=true: A 是 [K, M] (列主序逻辑)
    // TRANS_A=false: A 是 [M, K] (行主序逻辑)
    // TRANS_B=true: B 是 [N, K] (列主序逻辑)
    // TRANS_B=false: B 是 [K, N] (行主序逻辑)
    template <bool TRANS_A, bool TRANS_B>
    __global__ void gemm_tiled_kernel(const float *__restrict__ A,
                                      const float *__restrict__ B,
                                      float *__restrict__ C,
                                      int M, int N, int K, float alpha, float beta)
    {
        // 加 padding 避免 bank conflict
        __shared__ float tile_A[TILE_SIZE][TILE_SIZE + 1];
        __shared__ float tile_B[TILE_SIZE][TILE_SIZE + 1];

        // 输出矩阵 C 的坐标 (M, N)
        int row = blockIdx.y * TILE_SIZE + threadIdx.y; // M 方向
        int col = blockIdx.x * TILE_SIZE + threadIdx.x; // N 方向

        float sum = 0.0f;

        // 沿 K 维度滑动窗口
        for (int t = 0; t < (K + TILE_SIZE - 1) / TILE_SIZE; t++)
        {

            // ==========================================
            // 1. 加载 A 的 Tile 到 Shared Memory
            // 目标逻辑布局：tile_A[m][k]
            // ==========================================
            if constexpr (TRANS_A)
            {
                // A 是 [K, M]，内存布局 A[k][m]，m 连续
                // 为了合并访存，threadIdx.x 对应 m，threadIdx.y 对应 k
                int a_k = t * TILE_SIZE + threadIdx.y;          // K 方向
                int a_m = blockIdx.y * TILE_SIZE + threadIdx.x; // M 方向

                if (a_k < K && a_m < M)
                {
                    // 存入时交换索引，让 tile_A 逻辑上变成 [M_tile, K_tile]
                    tile_A[threadIdx.x][threadIdx.y] = A[a_k * M + a_m];
                }
                else
                {
                    tile_A[threadIdx.x][threadIdx.y] = 0.0f;
                }
            }
            else
            {
                // A 是 [M, K]，内存布局 A[m][k]，k 连续
                // 为了合并访存，threadIdx.x 对应 k，threadIdx.y 对应 m
                int a_m = blockIdx.y * TILE_SIZE + threadIdx.y; // M 方向
                int a_k = t * TILE_SIZE + threadIdx.x;          // K 方向

                if (a_m < M && a_k < K)
                {
                    // 直接存入，tile_A 逻辑上就是 [M_tile, K_tile]
                    tile_A[threadIdx.y][threadIdx.x] = A[a_m * K + a_k];
                }
                else
                {
                    tile_A[threadIdx.y][threadIdx.x] = 0.0f;
                }
            }

            // ==========================================
            // 2. 加载 B 的 Tile 到 Shared Memory
            // 目标逻辑布局：tile_B[k][n]
            // ==========================================
            if constexpr (TRANS_B)
            {
                // B 是 [N, K]，内存布局 B[n][k]，k 连续
                // 为了合并访存，threadIdx.x 对应 k，threadIdx.y 对应 n
                int b_n = blockIdx.x * TILE_SIZE + threadIdx.y; // N 方向
                int b_k = t * TILE_SIZE + threadIdx.x;          // K 方向

                if (b_n < N && b_k < K)
                {
                    // 存入时交换索引，让 tile_B 逻辑上变成 [K_tile, N_tile]
                    tile_B[threadIdx.x][threadIdx.y] = B[b_n * K + b_k];
                }
                else
                {
                    tile_B[threadIdx.x][threadIdx.y] = 0.0f;
                }
            }
            else
            {
                // B 是 [K, N]，内存布局 B[k][n]，n 连续
                // 为了合并访存，threadIdx.x 对应 n，threadIdx.y 对应 k
                int b_k = t * TILE_SIZE + threadIdx.y;          // K 方向
                int b_n = blockIdx.x * TILE_SIZE + threadIdx.x; // N 方向

                if (b_k < K && b_n < N)
                {
                    // 直接存入，tile_B 逻辑上就是 [K_tile, N_tile]
                    tile_B[threadIdx.y][threadIdx.x] = B[b_k * N + b_n];
                }
                else
                {
                    tile_B[threadIdx.y][threadIdx.x] = 0.0f;
                }
            }

            __syncthreads();

// ==========================================
// 3. 计算
// 此时 tile_A 逻辑上是 [M_tile, K_tile]
// 此时 tile_B 逻辑上是 [K_tile, N_tile]
// ==========================================
#pragma unroll
            for (int k = 0; k < TILE_SIZE; k++)
            {
                sum += tile_A[threadIdx.y][k] * tile_B[k][threadIdx.x];
            }

            __syncthreads();
        }

        // 写回结果
        if (row < M && col < N)
        {
            C[row * N + col] = sum;
        }
    }

    // ==========================================
    // Host 端调用示例与测试
    // ==========================================

    void launch_gemm(const float *d_A, const float *d_B, float *d_C,
                     int M, int N, int K, bool trans_a, bool trans_b, float alpha, float beta)
    {

        if (M <= 0 || N <= 0 || K <= 0)
        {
            std::cerr << "[gemm] 非法维度: M=" << M << " N=" << N
                      << " K=" << K << std::endl;
            throw std::runtime_error("gemm: invalid dimensions");
        }

        dim3 block(TILE_SIZE, TILE_SIZE);
        dim3 grid((N + TILE_SIZE - 1) / TILE_SIZE, (M + TILE_SIZE - 1) / TILE_SIZE);


        // 根据转置标志分发到对应的模板实例
        if (trans_a && trans_b)
        {
            gemm_tiled_kernel<true, true><<<grid, block>>>(d_A, d_B, d_C, M, N, K, alpha, beta);
        }
        else if (trans_a && !trans_b)
        {
            gemm_tiled_kernel<true, false><<<grid, block>>>(d_A, d_B, d_C, M, N, K, alpha, beta);
        }
        else if (!trans_a && trans_b)
        {
            gemm_tiled_kernel<false, true><<<grid, block>>>(d_A, d_B, d_C, M, N, K, alpha, beta);
        }
        else
        {
            gemm_tiled_kernel<false, false><<<grid, block>>>(d_A, d_B, d_C, M, N, K, alpha, beta);
        }

        cudaError_t launch_err = cudaGetLastError();
        if (launch_err != cudaSuccess)
        {
            std::cerr << "[gemm] launch failed: " << cudaGetErrorString(launch_err) << std::endl;
            exit(1);
        }
        cudaError_t sync_err = cudaDeviceSynchronize();
        if (sync_err != cudaSuccess)
        {
            std::cerr << "[gemm] exec failed: " << cudaGetErrorString(sync_err) << std::endl;
            exit(1);
        }
    }
}