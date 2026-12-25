#pragma once
#include "minillama/tensor.cuh"

namespace minillama
{

    void transformer_block_forward(
        Tensor &x,
        const Tensor &ln1_weight,
        const Tensor &wq, const Tensor &wk, const Tensor &wv, const Tensor &wo,
        const Tensor &ln2_weight,
        const Tensor &w_gate, const Tensor &w_up, const Tensor &w_down,
        int num_heads);

} // namespace minillama