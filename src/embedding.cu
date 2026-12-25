#include <cuda_runtime.h>
#include "minillama/embedding.cuh"

namespace minillama
{

    __global__ void embedding_kernel(
        const int *__restrict__ token_ids, // 输入 token ID [batch * seq_len]
        const float *__restrict__ weight,  // 权重矩阵 [vocab_size, dim]
        float *__restrict__ output,        // 输出向量 [batch * seq_len, dim]
        int dim)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int token_id = token_ids[idx];

        const float *src = weight + token_id * dim;
        float *dst = output + idx * dim;

        for (int i = 0; i < dim; i++)
        {
            dst[i] = src[i];
        }
    }

    void embedding_forward(
        const Inputs &token_ids,
        const Tensor &weight,
        Tensor &output)
    {
        int total_tokens = token_ids.size(); // batch * seq_len
        int dim = weight.lengthOfDim(-1);
        std::cout << "embedding_dim=" << dim<< std::endl;
        int block_size = 256;
        int grid_size = (total_tokens + block_size - 1) / block_size;

        embedding_kernel<<<grid_size, block_size>>>(
            token_ids.gpu_data(),
            weight.gpu_data(),
            output.gpu_data(),
            dim);
    }

} // namespace minillama