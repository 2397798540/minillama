#include <cuda_runtime.h>
#include "minillama/transpose.cuh"

namespace minillama
{

#define TILE_SIZE 32
    __global__ void transpose_kernel(const float *__restrict__ in,
                                     float *__restrict__ out,
                                     int rows, int cols)
    {
        __shared__ float tile[TILE_SIZE][TILE_SIZE + 1]; // 33 而不是 32，避免 bank conflict

        int x = blockIdx.x * TILE_SIZE + threadIdx.x;
        int y = blockIdx.y * TILE_SIZE + threadIdx.y;

        // 读：合并访问（同一 warp 内 threadIdx.x 连续 -> 地址连续）
        if (x < cols && y < rows)
        {
            tile[threadIdx.y][threadIdx.x] = in[y * cols + x];
        }
        __syncthreads();

        // 写：转置 block 坐标，转置线程坐标
        // 这样写的时候也是合并的
        int tx = blockIdx.y * TILE_SIZE + threadIdx.x;
        int ty = blockIdx.x * TILE_SIZE + threadIdx.y;
        if (tx < rows && ty < cols)
        {
            out[ty * rows + tx] = tile[threadIdx.x][threadIdx.y];
        }
    }

    void transpose(const Tensor &in, Tensor &out)
    {
        int rows = in.shape()[0];
        int cols = in.shape()[1];
        dim3 block(TILE_SIZE, TILE_SIZE);
        dim3 grid((cols + TILE_SIZE - 1) / TILE_SIZE, (rows + TILE_SIZE - 1) / TILE_SIZE);
        transpose_kernel<<<grid, block>>>(in.gpu_data(), out.gpu_data(), rows, cols);
    }
}