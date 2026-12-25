#include "minillama/transformer_block.cuh"
#include "minillama/layernorm.cuh"
#include "minillama/attention.cuh"
#include "minillama/ffn.cuh"
#include "minillama/gemm.cuh" // 假设里面有一个 add_kernel
#include "minillama/ops.cuh"

namespace minillama
{

    void transformer_block_forward(
        Tensor &x,
        const Tensor &ln1_weight,
        const Tensor &wq, const Tensor &wk, const Tensor &wv, const Tensor &wo,
        const Tensor &ln2_weight,
        const Tensor &w_gate, const Tensor &w_up, const Tensor &w_down,
        int num_heads)
    {
        // --- 1. Attention 分支 ---
        // 分配临时显存
        Tensor normed_x(x.shape());
        Tensor attn_out(x.shape());
        Tensor ffn_out(x.shape());
        // LayerNorm
        layernorm_forward(x, ln1_weight, normed_x);
        // Attention
        attention_forward(normed_x, wq, wk, wv, wo, attn_out, num_heads);

        // 残差连接: x = x + attn_out
        //int block_size = 256;
        //int grid_size = (total_elements + block_size - 1) / block_size;
        //add_kernel<<<grid_size, block_size>>>(x.gpu_data(), attn_out.gpu_data(), x.gpu_data(), total_elements);
        residual_add(x, attn_out, x);
        // --- 2. FFN 分支 ---
        // 复用 normed_x 显存
        

        // LayerNorm
        layernorm_forward(x, ln2_weight, normed_x);

        // FFN (SwiGLU)
        ffn_forward(normed_x, w_gate, w_up, w_down, ffn_out);

        // 残差连接: x = x + ffn_out
        //add_kernel<<<grid_size, block_size>>>(x.gpu_data(), ffn_out.gpu_data(), x.gpu_data(), total_elements);
        residual_add(x, ffn_out, x);
    }

} // namespace minillama