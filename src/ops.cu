#include "minillama/ops.cuh"
#include <cuda_runtime.h>

namespace minillama
{
    __global__ void matmul_kernel(const float *A, const float *B, float *C,
                                  int M, int N, int K)
    {
        int row = blockIdx.y * blockDim.y + threadIdx.y;
        int col = blockIdx.x * blockDim.x + threadIdx.x;
        if (row < M && col < K)
        {
            float sum = 0.0f;
            for (int k = 0; k < N; k++)
            {
                sum += A[row * N + k] * B[k * K + col];
            }
            C[row * K + col] = sum;
        }
    }


    Tensor matmul(const Tensor &A, const Tensor &B)
    {
        if (A.shape()[1] != B.shape()[0])
        {
            throw std::runtime_error("Shape mismatch");
        }

        int M = A.shape()[0];
        int N = A.shape()[1];
        int K = B.shape()[1];

        Tensor C({M, K}, Device::GPU);

        // 直接拿 GPU 指针
        const float *d_A = A.gpu_data();
        const float *d_B = B.gpu_data();
        float *d_C = C.gpu_data();

        // 启动 Kernel
        dim3 blockDim(16, 16);
        dim3 gridDim((K + 15) / 16, (M + 15) / 16);
        matmul_kernel<<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());

        return C;
    }

    __global__ void rmsnorm_kernel(const float *x, const float *w,
                                   float *y, int rows, int cols, float eps)
    {
        int row = blockIdx.x;
        if (row >= rows)
            return;

        extern __shared__ float red[];

        // 1. 计算平方和
        float sum = 0.0f;
        for (int i = threadIdx.x; i < cols; i += blockDim.x)
        {
            float v = x[row * cols + i];
            sum += v * v;
        }

        // 2. Block 内归约
        red[threadIdx.x] = sum;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1)
        {
            if (threadIdx.x < s)
                red[threadIdx.x] += red[threadIdx.x + s];
            __syncthreads();
        }

        // 3. RMS = sqrt(mean(x^2) + eps)
        float rms = sqrtf(red[0] / cols + eps);

        // 4. 归一化 + 缩放
        for (int i = threadIdx.x; i < cols; i += blockDim.x)
        {
            y[row * cols + i] = x[row * cols + i] / rms * w[i];
        }
    }

    void rmsnorm(const Tensor &x, const Tensor &w, Tensor &y, float eps)
    {
        int rows = x.size() / x.shape().back();
        int cols = x.shape().back();
        rmsnorm_kernel<<<rows, 256, 256 * sizeof(float)>>>(
            x.gpu_data(), w.gpu_data(), y.gpu_data(), rows, cols, eps);
    }

    // ---------- SiLU ----------
    // silu(x) = x * sigmoid(x) = x / (1 + exp(-x))
    __global__ void silu_kernel(const float *x, float *y, int n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n)
        {
            float v = x[i];
            y[i] = v / (1.0f + expf(-v));
        }
    }

    void silu(const Tensor &x, Tensor &y)
    {
        int n = x.size();
        silu_kernel<<<(n + 255) / 256, 256>>>(x.gpu_data(), y.gpu_data(), n);
    }

    // ---------- Residual Add ----------
    // c = a + b，逐元素
    __global__ void add_kernel(const float *a, const float *b, float *c, int n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n)
            c[i] = a[i] + b[i];
    }

    void residual_add(const Tensor &a, const Tensor &b, Tensor &c)
    {
        int n = a.size();
        add_kernel<<<(n + 255) / 256, 256>>>(a.gpu_data(), b.gpu_data(), c.gpu_data(), n);
    }

}