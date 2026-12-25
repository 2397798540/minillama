#include <cmath>
#include "minillama/tensor.cuh"
#include "minillama/ops.cuh"
#include "minillama/softmax.cuh"
#include "minillama/layernorm.cuh"

using namespace minillama;

// 简单的 CPU 参考实现，用于对比验证
void layernorm_cpu_reference(
    const float *input, const float *gamma, const float *beta,
    float *output, int rows, int cols, float epsilon)
{
    for (int i = 0; i < rows; ++i)
    {
        float mean = 0.0f;
        for (int j = 0; j < cols; ++j)
            mean += input[i * cols + j];
        mean /= cols;

        float var = 0.0f;
        for (int j = 0; j < cols; ++j)
        {
            float diff = input[i * cols + j] - mean;
            var += diff * diff;
        }
        var /= cols;

        float inv_std = 1.0f / std::sqrt(var + epsilon);
        for (int j = 0; j < cols; ++j)
        {
            float normalized = (input[i * cols + j] - mean) * inv_std;
            output[i * cols + j] = normalized * gamma[j] + beta[j];
        }
    }
}

int main()
{
    int rows = 4;
    int cols = 8;
    int size = rows * cols;

    std::cout << "=== LayerNorm Test Start ===" << std::endl;

    // 1. 准备 Host 端数据
    std::vector<float> h_input(size);
    std::vector<float> h_gamma(cols, 1.0f);
    std::vector<float> h_beta(cols, 0.0f);
    std::vector<float> h_output_ref(size);

    for (int i = 0; i < size; ++i)
    {
        h_input[i] = static_cast<float>(i % 10) + 1.0f;
    }

    // 2. 直接在 GPU 上构造 Tensor 对象 (显存由 RAII 自动管理)
    Tensor d_input({rows, cols}, h_input, Device::GPU);
    Tensor d_gamma({cols}, h_gamma, Device::GPU);
    Tensor d_beta({cols}, h_beta, Device::GPU);
    Tensor d_output({rows, cols}, Device::GPU);

    // 4. 调用封装好的 LayerNorm 算子
    std::cout << "Running GPU LayerNorm..." << std::endl;
    d_output = layernorm(d_input, d_gamma, d_beta, 1e-5f);

    // 5. 将 GPU 结果拷回 Host

    // 6. 运行 CPU 参考实现进行对比
    std::cout << "Running CPU Reference..." << std::endl;
    layernorm_cpu_reference(h_input.data(), h_gamma.data(), h_beta.data(),
                            h_output_ref.data(), rows, cols, 1e-5f);

    // 7. 验证结果
    bool pass = true;
    float max_diff = 0.0f;
    for (int i = 0; i < size; ++i)
    {
        float diff = std::abs(d_output.data()[i] - h_output_ref[i]);
        if (diff > 1e-4f)
        {
            pass = false;
            max_diff = std::max(max_diff, diff);
            std::cerr << "Mismatch at index " << i
                      << ": GPU=" << d_output.data()[i]
                      << " CPU=" << h_output_ref[i] << std::endl;
        }
    }

    if (pass)
    {
        std::cout << "✅ Test Passed! Max difference: " << max_diff << std::endl;
    }
    else
    {
        std::cerr << "❌ Test Failed! Max difference: " << max_diff << std::endl;
    }

    return 0;
}