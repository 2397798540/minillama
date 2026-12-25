#include <cuda_runtime.h>
#include <math.h>
#include "minillama/ffn.cuh"
#include "minillama/gemm.cuh"

namespace minillama
{

    // SwiGLU 激活 Kernel
    // 公式: output = (x * sigmoid(x)) * y
    // 这里 x 是 gate 分支的结果, y 是 up 分支的结果
    __global__ void swiglu_kernel(
        const float *__restrict__ gate_out,
        const float *__restrict__ up_out,
        float *__restrict__ output,
        int total_elements)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < total_elements)
        {
            float x = gate_out[idx];
            float y = up_out[idx];

            // Swish/SiLU 激活函数: x * sigmoid(x)
            float sigmoid_x = 1.0f / (1.0f + expf(-x));
            float swish_x = x * sigmoid_x;

            // 逐元素相乘
            output[idx] = swish_x * y;
        }
    }

    void ffn_forward(
        Tensor &x,
        const Tensor &w_gate,
        const Tensor &w_up,
        const Tensor &w_down,
        Tensor &out)
    {
        // 假设 x 已经被 reshape 为 [batch * seq_len, dim]

        int dim = x.lengthOfDim(-1);
        int rows = x.size() / dim;
        // Llama 的 FFN 中间层维度通常是 dim 的 4 倍 (或者 8/3 倍，取决于具体配置)
        // 这里假设 w_gate 和 w_up 的输出维度是 intermediate_dim
        int intermediate_dim = w_gate.shape()[1];

        // 1. 分配临时显存
        Tensor gate_out({rows, intermediate_dim});
        Tensor up_out({rows, intermediate_dim});
        Tensor swiglu_out({rows, intermediate_dim});

        // 2. 两次 Linear 投影 (GEMM)
        // gate = x @ w_gate
        launch_gemm(x.gpu_data(), w_gate.gpu_data(), gate_out.gpu_data(),
                    rows, intermediate_dim, dim, false, false, 1.0f, 0.0f);

        // up = x @ w_up
        launch_gemm(x.gpu_data(), w_up.gpu_data(), up_out.gpu_data(),
                    rows, intermediate_dim, dim, false, false, 1.0f, 0.0f);

        // 3. 执行 SwiGLU 激活
        int total_elements = rows * intermediate_dim;
        int block_size = 256;
        int grid_size = (total_elements + block_size - 1) / block_size;

        swiglu_kernel<<<grid_size, block_size>>>(
            gate_out.gpu_data(),
            up_out.gpu_data(),
            swiglu_out.gpu_data(),
            total_elements);

        // 4. 最后一次 Linear 投影 (GEMM)
        // out = swiglu_out @ w_down
        launch_gemm(swiglu_out.gpu_data(), w_down.gpu_data(), out.gpu_data(),
                    rows, dim, intermediate_dim, false, false, 1.0f, 0.0f);
    }

} // namespace minillama