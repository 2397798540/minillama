#pragma once
#include "tensor.cuh"

namespace minillama {

void ffn_forward(
    Tensor& x, 
    const Tensor& w_gate, 
    const Tensor& w_up, 
    const Tensor& w_down, 
    Tensor& out
);

} // namespace minillama