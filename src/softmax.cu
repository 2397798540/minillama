#include <cuda_runtime.h>
#include <math.h>
#include "minillama/softmax.cuh"

namespace minillama
{

    // ==========================================
    // Softmax Kernel
    // ==========================================
    __global__ void softmax_kernel(const float *input, float *output,
                                   int rows, int cols)
    {
        int row = blockIdx.x * blockDim.x + threadIdx.x;

        if (row >= rows)
            return;

        const float *in_ptr = input + row * cols;
        float *out_ptr = output + row * cols;

        float max_val = -INFINITY;
        for (int i = 0; i < cols; i++)
        {
            max_val = fmaxf(max_val, in_ptr[i]);
        }

        float sum = 0.0f;
        for (int i = 0; i < cols; i++)
        {
            float exp_val = expf(in_ptr[i] - max_val);
            out_ptr[i] = exp_val;
            sum += exp_val;
        }

        float inv_sum = 1.0f / sum;
        for (int i = 0; i < cols; i++)
        {
            out_ptr[i] *= inv_sum;
        }
    }

    // ==========================================
    // Host 端封装
    // ==========================================
    void softmax_launch(const float *input, float *output,
                        int rows, int cols)
    {

        int blockSize = 256;
        int gridSize = (rows + blockSize - 1) / blockSize;


        softmax_kernel<<<gridSize, blockSize>>>(
            input, output, rows, cols);
        printf("Softmax launch: rows=%d, cols=%d, gridSize=%d\n", rows, cols, gridSize);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());

        return;
    }

} // namespace minillama