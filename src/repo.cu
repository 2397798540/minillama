#include <cuda_runtime.h>
#include <math.h>
#include "minillama/repo.cuh"

#define LDST128BITS(value) (reinterpret_cast<float4 *>(&(value))[0])

namespace minillama
{

    __global__ void rope_fp32x4_kernel(float *x, int batch_size, int seq_len, int num_heads, int head_dim, float base)
    {
        // 1. 线程索引映射
        int batch_head_idx = blockIdx.x; // 范围: [0, batch_size * num_heads)
        int pos = blockIdx.y;            // 当前处理的 token 位置
        int tid = threadIdx.x;

        int f_idx = tid * 4;
        if (f_idx >= head_dim / 2)
            return;

        // 2. 从 batch_head_idx 中解出 batch 和 head
        int batch_idx = batch_head_idx / num_heads;
        int head_idx = batch_head_idx % num_heads;

        // 3. 正确的内存偏移计算
        // 布局: [batch_size, seq_len, num_heads, head_dim]
        // 偏移 = batch_idx * (seq_len * num_heads * head_dim)
        //      + pos * (num_heads * head_dim)
        //      + head_idx * head_dim
        //      + f_idx
        int idx = batch_idx * (seq_len * num_heads * head_dim) + pos * (num_heads * head_dim) + head_idx * head_dim + f_idx;

        // 4. 向量化读取
        float4 x1 = LDST128BITS(x[idx]);
        float4 x2 = LDST128BITS(x[idx + head_dim / 2]);

        // 5. 实时计算 inv_freq 和 sin/cos
        float inv_freq[4], c[4], s[4];
#pragma unroll
        for (int i = 0; i < 4; i++)
        {
            inv_freq[i] = 1.0f / __powf(base, (2.0f * (f_idx + i)) / head_dim);
            __sincosf(pos * inv_freq[i], &s[i], &c[i]);
        }

        // 6. 执行二维旋转
        float4 x1_new, x2_new;
        x1_new.x = x1.x * c[0] - x2.x * s[0];
        x1_new.y = x1.y * c[1] - x2.y * s[1];
        x1_new.z = x1.z * c[2] - x2.z * s[2];
        x1_new.w = x1.w * c[3] - x2.w * s[3];

        x2_new.x = x2.x * c[0] + x1.x * s[0];
        x2_new.y = x2.y * c[1] + x1.y * s[1];
        x2_new.z = x2.z * c[2] + x1.z * s[2];
        x2_new.w = x2.w * c[3] + x1.w * s[3];

        // 7. 向量化写回
        LDST128BITS(x[idx]) = x1_new;
        LDST128BITS(x[idx + head_dim / 2]) = x2_new;
    }

    // Host 端封装
    void rope_launch(float *qk_data, int batch_size, int seq_len, int num_heads, int head_dim, float base)
    {
        dim3 grid(batch_size * num_heads, seq_len);
        int block_size = head_dim / 8;

        rope_fp32x4_kernel<<<grid, block_size>>>(qk_data, batch_size, seq_len, num_heads, head_dim, base);

        CHECK_CUDA(cudaGetLastError());
    }
}