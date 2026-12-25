#include "minillama/layernorm.cuh"
#include <cuda_runtime.h>
#include <math.h>

namespace minillama
{

    // 简洁版 Block 归约：利用 Shared Memory 进行树形求和
    __device__ float blockReduceSum(float val)
    {
        // 假设 blockDim.x 最大为 1024
        __shared__ float shared[1024];

        int tid = threadIdx.x;
        int block_size = blockDim.x;

        // 1. 每个线程把自己的值存入 Shared Memory
        shared[tid] = val;
        __syncthreads();

        // 2. 树形归约：每次折半，活跃线程数减半
        for (int stride = block_size / 2; stride > 0; stride >>= 1)
        {
            if (tid < stride)
            {
                shared[tid] += shared[tid + stride];
            }
            __syncthreads(); // 必须同步，确保上一层加法完成
        }

        return shared[0];
    }

    // LayerNorm Kernel：一个 Block 处理一行
    __global__ void layernorm_kernel(
        const float *__restrict__ input,
        const float *__restrict__ weight,
        float *__restrict__ output,
        int dim, float eps)
    {
        int row_idx = blockIdx.x;
        const float *row_input = input + row_idx * dim;
        float *row_output = output + row_idx * dim;

        // 1. 计算均值 (多线程并行累加)
        float thread_sum = 0.0f;
        for (int i = threadIdx.x; i < dim; i += blockDim.x)
        {
            thread_sum += row_input[i];
        }
        float mean = blockReduceSum(thread_sum) / dim;

        // 2. 计算方差
        float thread_var_sum = 0.0f;
        for (int i = threadIdx.x; i < dim; i += blockDim.x)
        {
            float diff = row_input[i] - mean;
            thread_var_sum += diff * diff;
        }
        float var = blockReduceSum(thread_var_sum) / dim;
        float inv_std = 1.0f / sqrtf(var + eps);

        // 3. 归一化并应用仿射变换
        for (int i = threadIdx.x; i < dim; i += blockDim.x)
        {
            float normalized = (row_input[i] - mean) * inv_std;
            row_output[i] = normalized * weight[i];
        }
    }

    void layernorm_forward(
        const Tensor &input,
        const Tensor &weight,
        Tensor &output,
        float eps)
    {
        int dim = input.lengthOfDim(-1);
        int rows = input.size()/dim;

        // 配置执行参数
        int block_size = 256; // 一个 Block 256 个线程，处理一行
        dim3 grid(rows);
        dim3 block(block_size);

        layernorm_kernel<<<grid, block>>>(
            input.gpu_data(),
            weight.gpu_data(),
            output.gpu_data(),
            dim, eps);
    }

} // namespace minillama