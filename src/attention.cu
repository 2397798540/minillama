#include <math.h>
#include "minillama/attention.cuh"
#include "minillama/gemm.cuh"
#include "minillama/softmax.cuh"
#include "minillama/repo.cuh"

namespace minillama
{
    __global__ void scale_mask_kernel(float *scores, int seq_len, float scale)
    {
        int row = blockIdx.y * blockDim.y + threadIdx.y;
        int col = blockIdx.x * blockDim.x + threadIdx.x;
        if (row < seq_len && col < seq_len)
        {
            int idx = row * seq_len + col;
            scores[idx] *= scale;
            if (col > row)
                scores[idx] = -INFINITY;
        }
    }

    void attention_forward(
        const Tensor &x,
        const Tensor &wq, const Tensor &wk, const Tensor &wv, const Tensor &wo,
        Tensor &out,
        int num_heads
        // cudaStream_t stream = 0
    )
    {
        // 1. 从 Tensor 中提取维度
        int batch = x.shape()[0];
        int seq_len = x.shape()[1];
        int dim = x.shape()[2];
        int head_dim = dim / num_heads;
        float scale = 1.0f / sqrtf((float)head_dim);

        // 2. 使用 Tensor 自动管理临时显存
        Tensor q({batch, seq_len, dim});
        Tensor k({batch, seq_len, dim});
        Tensor v({batch, seq_len, dim});
        Tensor scores({batch, num_heads, seq_len, seq_len});
        Tensor attn_out({batch, seq_len, dim});

        // 3. 线性投影 (传入底层 d_ptr 给 GEMM)
        launch_gemm(x.gpu_data(), wq.gpu_data(), q.gpu_data(), batch * seq_len, dim, dim, false, false, 1.0f, 0.0f);
        launch_gemm(x.gpu_data(), wk.gpu_data(), k.gpu_data(), batch * seq_len, dim, dim, false, false, 1.0f, 0.0f);
        launch_gemm(x.gpu_data(), wv.gpu_data(), v.gpu_data(), batch * seq_len, dim, dim, false, false, 1.0f, 0.0f);
        //4.repo
        std::cout<<"front:"<<q.data()[0]<<"  "<<q.data()[dim]<<std::endl;
        rope_launch(q.gpu_data(), batch, seq_len, num_heads, head_dim);
        rope_launch(k.gpu_data(), batch, seq_len, num_heads, head_dim);
        std::cout<<"after:"<<q.data()[0]<<"  "<<q.data()[dim]<<std::endl;
        // 5. 多头循环
        for (int b = 0; b < batch; b++)
        {
            for (int h = 0; h < num_heads; h++)
            {
                // 计算偏移量
                int offset = (b * num_heads + h);
                float *q_ptr = q.gpu_data() + offset * seq_len * head_dim;
                float *k_ptr = k.gpu_data() + offset * seq_len * head_dim;
                float *v_ptr = v.gpu_data() + offset * seq_len * head_dim;
                float *scores_ptr = scores.gpu_data() + offset * seq_len * seq_len;
                float *out_ptr = attn_out.gpu_data() + offset * seq_len * head_dim;

                // Q * K^T
                launch_gemm(q_ptr, k_ptr, scores_ptr, seq_len, seq_len, head_dim, false, true, 1.0f, 0.0f);

                // Scale & Mask
                dim3 block(16, 16);
                dim3 grid((seq_len + 15) / 16, (seq_len + 15) / 16);
                scale_mask_kernel<<<grid, block>>>(scores_ptr, seq_len, scale);

                // Softmax 
                softmax_launch(scores_ptr, scores_ptr, seq_len, seq_len);

                // Scores * V
                launch_gemm(scores_ptr, v_ptr, out_ptr, seq_len, head_dim, seq_len, false, false, 1.0f, 0.0f);
            }
        }

        // 6. 输出投影
        launch_gemm(attn_out.gpu_data(), wo.gpu_data(), out.gpu_data(), batch * seq_len, dim, dim, false, false, 1.0f, 0.0f);
    }

} // namespace minillama