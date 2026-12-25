#pragma once
#include <vector>
#include <string>
#include "tensor.cuh"
#include "inputs.cuh"
#include "gguf_loader.cuh"


namespace minillama
{


    // 1. 模型超参数配置
    struct LlamaConfig
    {
        int vocab_size = 32000;       // 词表大小
        int hidden_dim = 4096;        // 隐藏层维度 (dim)
        int num_layers = 32;          // Transformer 层数
        int num_heads = 32;           // 注意力头数
        int intermediate_dim = 11008; // FFN 中间层维度
        int max_seq_len = 2048;       // 最大序列长度
        float norm_eps = 1e-5f;       // LayerNorm/RMSNorm 的 epsilon
    };

    // 2. 单层 Transformer 的权重集合
    struct TransformerBlockWeights
    {
        Tensor ln1_w;   // Attention 前的 Norm
        Tensor wq, wk, wv, wo; // Attention 的四个投影矩阵

        Tensor ln2_w;         // FFN 前的 Norm
        Tensor w_gate, w_up, w_down; // SwiGLU FFN 的三个权重
    };

    // 3. 模型的所有权重集合
    struct LlamaWeights
    {
        Tensor tok_emb;                              // Token Embedding 矩阵 [vocab_size, hidden_dim]
        std::vector<TransformerBlockWeights> layers; // 每一层的权重
        Tensor final_ln_w;               // 最后一层的 Norm
        // 注意：Llama 通常不使用 bias，所以这里没有定义 bias 相关的 Tensor
    };

    // 4. Llama 模型主类
    class LlamaModel
    {
    public:
        // 构造函数与析构函数
        LlamaModel(const LlamaConfig &config, Device dev = Device::GPU);
        ~LlamaModel();

         // 禁止拷贝，允许移动
        LlamaModel(const LlamaModel &) = delete;
        LlamaModel &operator=(const LlamaModel &) = delete;
        LlamaModel(LlamaModel &&) noexcept;
        LlamaModel &operator=(LlamaModel &&) noexcept;

        void forward(const Inputs &token_ids, Tensor &output_probs);
        void load_weights(const std::string &bin_path,
                                  const std::string &idx_path);

        const LlamaConfig &get_config() const { return config_; }
        void debug_print_weights() const;

    private:
        void allocate_weights(); 
        void init_weights(); 

        LlamaConfig config_;
        LlamaWeights weights_;
        Device device_;

        int batch_size_ = 0;
        int seq_len_ = 0;
    };
}

