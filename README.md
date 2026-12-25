# MiniLlama

一个从零实现的轻量级 LLaMA 推理框架，重点在于手写 CUDA 算子
与低显存环境下的训练策略。

## 项目背景
随着大模型参数量的爆炸式增长，显存墙和计算效率成为了推理与训练的核心瓶颈。市面上的主流框架（如 PyTorch/HuggingFace）虽然封装完善，但性能还是不如c++/cuda。
1.研究学习
2.探究大模型在c++/cuda写的推理引擎上的真实计算开销与访存瓶颈


## 核心特性
- 手写 RMSNorm / RoPE / SwiGLU 算子（PyTorch 实现 + CUDA 实现）
- 自定义 CUDA kernel
- TODO（激活重计算 + 梯度累积,KV Cache、Flash Attention、量化等）

## 性能对比

| 算子 | PyTorch 原生 | 我的 CUDA 实现 | 加速比 |
|------|-------------|---------------|--------|
| RMSNorm | x ms | y ms | x.x× |
| RoPE | ... | ... | ... |

| 场景 | 显存占用 | 吞吐 (tokens/s) |
|------|---------|----------------|
| 基线 | x.x GB | xx |
| + 重计算 | x.x GB | xx |

## 快速开始
### 环境
- Python 3.10 / CUDA 12.8
- 硬件：NVIDIA RTX 3060 (6GB)

### 安装与运行
bash compiler.sh

## 项目结构
miniLlama-CPP
    --build
    --include/minilama
        --attention.cuh  attention计算过程
        --embedding.cuh
        --ffn.cuh        ffn计算过程
        --gemm.cuh       gemms算子
        --gguf_loader.cuh   读取weights文件
        --inputs.cuh
    --src
        --weights(llama3 0.5b weight)
        --attenton.cu
        --export_weights.py 读取模型中的数据形成weights文件夹下的文件
        --ffn.cu


## 实现说明



