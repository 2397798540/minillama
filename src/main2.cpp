#include <iostream>
#include <vector>
#include "minillama/model.cuh"

using namespace minillama;

int main()
{
    int device_count = 0;
    cudaGetDeviceCount(&device_count);
    if (device_count == 0)
    {
        std::cerr << "未检测到 CUDA 设备！" << std::endl;
        return -1;
    }
    std::cout << "检测到 " << device_count << " 个 CUDA 设备" << std::endl;

    cudaSetDevice(0);
    // 1. 配置一个极小的模型，专门用来验证 CUDA Kernel 逻辑
    LlamaConfig config;
    config.vocab_size = 128256; // 词表极小
    config.hidden_dim = 2048; // 维度极小
    config.num_layers = 4;   // 只有 2 层
    config.num_heads = 32;    // 4 个头
    config.intermediate_dim = 8192;
    config.max_seq_len = 10;

    std::cout << ">>> 正在初始化模型..." << std::endl;
    LlamaModel model(config);

    // 2. 关键步骤：初始化权重！
    // 如果不初始化，显存里是垃圾数据，跑 GEMM 会直接算出 NaN
    std::cout << ">>> 正在填充测试权重..." << std::endl;
    // 这里需要遍历 model 内部的 weights_ 并填充数据
    // 为了演示，我们假设 model 提供了一个 debug_fill_weights 方法
    // 或者你可以手动遍历填充，例如：
    // fill_tensor(model.weights_.tok_emb, 0.01f);
    // for(auto& layer : model.weights_.layers) {
    //     fill_tensor(layer.wq, 0.01f);
    //     // ... 填充其他权重
    // }
    std::string bin_path = "/home/wmh/application/MiniLlama-CPP/src/weights/model.bin";
    std::string idx_path = "/home/wmh/application/MiniLlama-CPP/src/weights/model.index";
    model.load_weights(bin_path, idx_path);
    model.debug_print_weights();

    // 3. 准备输入数据 (Batch=1, SeqLen=5)
    int batch = 1;
    int seq_len = 5;

    // 准备一些随机的 Token ID
    std::vector<int> h_tokens = {1, 5, 10, 2, 8};
    Inputs input_ids({batch, seq_len}, h_tokens, Device::GPU);

    // 4. 准备输出 Tensor
    Tensor output_probs({batch, seq_len, config.vocab_size});

    // 5. 执行前向传播
    std::cout << ">>> 开始执行 Forward..." << std::endl;
    try
    {
        model.forward(input_ids, output_probs);

        // 同步 GPU，确保没有异步报错
        cudaDeviceSynchronize();
        std::cout << ">>> Forward 执行成功！" << std::endl;

        auto x_vec = output_probs.to_vector();
        float x_sum = 0;
        for (float v : x_vec)
            x_sum += v;
        std::cout << "[Debug] after forward: sum=" << x_sum << std::endl;

        // 6. 拷贝结果回 Host 检查
        std::vector<float> h_out(batch * seq_len * config.vocab_size);
        cudaMemcpy(h_out.data(), output_probs.gpu_data(), h_out.size() * sizeof(float), cudaMemcpyDeviceToHost);

        // 打印前 5 个概率值看看
        std::cout << ">>> 输出前 5 个概率值: ";
        for (int i = 0; i < 5; i++)
            std::cout << h_out[i] << " ";
        std::cout << std::endl;
    }
    catch (const std::exception &e)
    {
        std::cerr << ">>> 发生错误: " << e.what() << std::endl;
    }

    return 0;
}