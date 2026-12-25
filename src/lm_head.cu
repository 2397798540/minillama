#include "minillama/tensor.cuh"
#include "minillama/gemm.cuh"
#include "minillama/softmax.cuh" // 假设你之前已经实现了 softmax

namespace minillama
{

    void lm_head_forward(
        const Tensor &hidden_states,  // [batch, seq_len, dim]
        const Tensor &lm_head_weight, // [vocab_size, dim] (通常与 Embedding 权重共享)
        Tensor &logits,               // [batch * seq_len, vocab_size]
        Tensor &probabilities         // [batch * seq_len, vocab_size]
    )
    {
        
        int dim = hidden_states.lengthOfDim(-1);
        int rows = hidden_states.size()/dim;
        int vocab_size = lm_head_weight.shape()[0];
        printf("lm_head gemm launch: rows=%d, dim=%d, vocab_size=%d\n", rows,dim, vocab_size);
        // 1. 执行 GEMM: logits = hidden_states @ lm_head_weight.T
        launch_gemm(
            hidden_states.gpu_data(),
            lm_head_weight.gpu_data(),
            logits.gpu_data(),
            rows, vocab_size, dim,
            false, true, // trans_a=false, trans_b=true
            1.0f, 0.0f);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            printf("Softmax Kernel Launch Error: %s\n", cudaGetErrorString(err));
        }

        // 2. 强制等待 Kernel 执行完毕（同步）
        cudaDeviceSynchronize();

        // 2. 执行 Softmax (按行归一化)
        softmax_launch(logits.gpu_data(), probabilities.gpu_data(), rows, vocab_size);
        printf("lm_head Softmax launch: rows=%d, cols=%d\n", rows, vocab_size);
        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            printf("Softmax Kernel Launch Error: %s\n", cudaGetErrorString(err));
        }

        // 2. 强制等待 Kernel 执行完毕（同步）
        cudaDeviceSynchronize();
    }

} // namespace minillama