#include <fstream>
#include <stdexcept>
#include <cmath>
#include "minillama/model.cuh"
#include "minillama/embedding.cuh"
#include "minillama/layernorm.cuh"
#include "minillama/lm_head.cuh"
#include "minillama/transformer_block.cuh"

namespace minillama
{

    // ---------- 构造 / 析构 ----------

    LlamaModel::LlamaModel(const LlamaConfig &config, Device dev)
        : config_(config), device_(dev)
    {
        allocate_weights();
        // init_weights();
    }

    LlamaModel::~LlamaModel() = default;

    LlamaModel::LlamaModel(LlamaModel &&) noexcept = default;
    LlamaModel &LlamaModel::operator=(LlamaModel &&) noexcept = default;

    // ---------- 权重分配 ----------

    void LlamaModel::allocate_weights()
    {
        const int d = config_.hidden_dim;
        const int di = config_.intermediate_dim;
        const int V = config_.vocab_size;
        const int L = config_.num_layers;

        weights_.tok_emb = Tensor({V, d}, device_);

        weights_.layers.resize(L);
        for (int i = 0; i < L; ++i)
        {
            auto &w = weights_.layers[i];
            w.ln1_w = Tensor({d}, device_);
            w.wq = Tensor({d, d}, device_);
            w.wk = Tensor({d, d}, device_);
            w.wv = Tensor({d, d}, device_);
            w.wo = Tensor({d, d}, device_);

            w.ln2_w = Tensor({d}, device_);
            w.w_gate = Tensor({di, d}, device_);
            w.w_up = Tensor({di, d}, device_);
            w.w_down = Tensor({d, di}, device_);
        }

        weights_.final_ln_w = Tensor({d}, device_);
    }


    void LlamaModel::init_weights()
    {
        weights_.tok_emb.fill(0.02f);
        weights_.final_ln_w.fill(1.0f);

        for (auto &w : weights_.layers)
        {
            w.ln1_w.fill(1.0f);
            w.ln2_w.fill(1.0f);

            // 线性层用 Xavier 近似：std = sqrt(2 / (fan_in + fan_out))
            auto init_linear = [&](Tensor &t)
            {
                int fan_in = t.shape()[1];
                int fan_out = t.shape()[0];
                float std = std::sqrt(2.0f / (fan_in + fan_out));
                t.fill(std);
            };

            init_linear(w.wq);
            init_linear(w.wk);
            init_linear(w.wv);
            init_linear(w.wo);
            init_linear(w.w_gate);
            init_linear(w.w_up);
            init_linear(w.w_down);
        }
    }

    // ---------- 权重加载 ----------

    void LlamaModel::load_weights(const std::string &bin_path,
                                  const std::string &idx_path)
    {
        WeightFile wf(bin_path, idx_path);

        weights_.tok_emb = wf.load("tok_emb", Device::GPU);

        weights_.layers.resize(config_.num_layers);
        for (int i = 0; i < config_.num_layers; ++i)
        {
            auto &b = weights_.layers[i];
            std::string p = "block" + std::to_string(i) + "_";
            b.ln1_w = wf.load(p + "attn_norm_w", Device::GPU);
            b.wq = wf.load(p + "wq", Device::GPU);
            b.wk = wf.load(p + "wk", Device::GPU);
            b.wv = wf.load(p + "wv", Device::GPU);
            b.wo = wf.load(p + "wo", Device::GPU);
            b.ln2_w = wf.load(p + "ffn_norm_w", Device::GPU);
            b.w_up = wf.load(p + "w_up", Device::GPU);
            b.w_gate = wf.load(p + "w_gate", Device::GPU);
            b.w_down = wf.load(p + "w_down", Device::GPU);
        }
        weights_.final_ln_w = wf.load("final_norm_w", Device::GPU);
        std::cout << "权重加载完成" << std::endl;
    }

    // ---------- 前向传播（骨架）----------

    void LlamaModel::forward(const Inputs &token_ids, Tensor &output_probs)
    {
        int batch_size = token_ids.shape()[0];
        int seq_len = token_ids.shape()[1];

        Tensor x({batch_size, seq_len, config_.hidden_dim});
        embedding_forward(token_ids, weights_.tok_emb, x);

        for (int i = 0; i < config_.num_layers; i++)
        {
            transformer_block_forward(
                x,
                weights_.layers[i].ln1_w,
                weights_.layers[i].wq, weights_.layers[i].wk, weights_.layers[i].wv, weights_.layers[i].wo,
                weights_.layers[i].ln2_w,
                weights_.layers[i].w_gate, weights_.layers[i].w_up, weights_.layers[i].w_down,
                config_.num_heads);
        }

        Tensor final_normed({batch_size, seq_len, config_.hidden_dim});
        layernorm_forward(x, weights_.final_ln_w, final_normed);


        Tensor logits({batch_size * seq_len, config_.vocab_size});
        lm_head_forward(final_normed, weights_.tok_emb, logits, output_probs); // 权重共享


    }

    void LlamaModel::debug_print_weights() const
    {
        auto wq = weights_.layers[0].wq.to_vector();

        float sum = 0;
        int zero_cnt = 0;
        for (float v : wq)
        {
            sum += v;
            if (v == 0.0f)
                zero_cnt++;
        }

        std::cout << "【权重检查】block0_wq sum: " << sum
                  << ", zero count: " << zero_cnt << "/" << wq.size() << std::endl;
    }

} // namespace minillama