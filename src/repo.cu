#include <cuda_runtime.h>
#include <math.h>
#include "minillama/repo.cuh"

#define LDST128BITS(value) (reinterpret_cast<float4 *>(&(value))[0])

namespace minillama
{

    // 核心优化：向量化 + 以算代读
    // 假设 head_dim 是 4 的倍数（Llama 系列通常是 64, 128 等，完美符合）
    __global__ void rope_fp32x4_kernel(float *x, int seq_len, int num_heads, int head_dim, float base)
    {
        // 1. 线程索引映射
        // 每个 Block 处理一个 (batch, head) 组合，每个线程处理 4 个维度
        int batch_head_idx = blockIdx.x;
        int pos = blockIdx.y; // 当前处理的 token 位置 (seq_len)
        int tid = threadIdx.x;

        // 计算当前线程负责处理的维度偏移（每次处理 4 个 float）
        int f_idx = tid * 4;
        if (f_idx >= head_dim / 2)
            return; // 只需要处理前一半维度

        // 计算全局内存偏移量
        // 布局: [batch_size, seq_len, num_heads, head_dim]
        // 这里简化，假设 batch_size=1，或者你把 batch 和 seq_len 融合进 pos 里
        int idx = batch_head_idx * (seq_len * head_dim) + pos * head_dim + f_idx;

        // 2. 向量化读取 (一次读 4 个 float)
        // x1 是前一半维度，x2 是后一半维度
        float4 x1 = LDST128BITS(x[idx]);
        float4 x2 = LDST128BITS(x[idx + head_dim / 2]);

        // 3. 实时计算 inv_freq 和 sin/cos (以算代读)
        float inv_freq[4], c[4], s[4];
#pragma unroll
        for (int i = 0; i < 4; i++)
        {
            // θ_i = 1 / (base^(2i/d))
            inv_freq[i] = 1.0f / __powf(base, (2.0f * (f_idx + i)) / head_dim);
            // 使用 CUDA 内置的快速数学函数
            __sincosf(pos * inv_freq[i], &s[i], &c[i]);
        }

        // 4. 执行二维旋转
        float4 x1_new, x2_new;
        x1_new.x = x1.x * c[0] - x2.x * s[0];
        x1_new.y = x1.y * c[1] - x2.y * s[1];
        x1_new.z = x1.z * c[2] - x2.z * s[2];
        x1_new.w = x1.w * c[3] - x2.w * s[3];

        x2_new.x = x2.x * c[0] + x1.x * s[0];
        x2_new.y = x2.y * c[1] + x1.y * s[1];
        x2_new.z = x2.z * c[2] + x1.z * s[2];
        x2_new.w = x2.w * c[3] + x1.w * s[3];

        // 5. 向量化写回
        LDST128BITS(x[idx]) = x1_new;
        LDST128BITS(x[idx + head_dim / 2]) = x2_new;
    }

    // Host 端封装
    void rope_launch(float *qk_data, int batch_size, int seq_len, int num_heads, int head_dim, float base)
    {
        // 每个 Block 处理一个 (batch, head)，Grid 的 Y 轴处理 seq_len
        dim3 grid(batch_size * num_heads, seq_len);
        // 每个线程处理 4 个维度，所以需要的线程数是 head_dim / 2 / 4
        int block_size = head_dim / 8;

        rope_fp32x4_kernel<<<grid, block_size>>>(qk_data, seq_len, num_heads, head_dim, base);

        CHECK_CUDA(cudaGetLastError());
        // 注意：如果是推理阶段，这里可以不加 Synchronize 以提升流水线效率，但在 Debug 时建议加上
        // CHECK_CUDA(cudaDeviceSynchronize());
    }

} // namespace minillama