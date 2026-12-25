# export_weights.py
import os, struct, numpy as np, torch

def export(model, out_dir="weights"):
    os.makedirs(out_dir, exist_ok=True)
    bin_path = os.path.join(out_dir, "model.bin")
    idx_path = os.path.join(out_dir, "model.index")

    # 按你 C++ 里 LlamaWeights 的成员顺序排列，顺序必须和 load_weights 一致
    items = []
    def add(name, tensor, transpose=False):
        a = tensor.detach().cpu().float().numpy()
        if transpose: a = a.T 
        items.append((name, np.ascontiguousarray(a)))

    sd = model.state_dict()
    add("tok_emb", sd["model.embed_tokens.weight"])

    n_layers = model.config.num_hidden_layers
    for i in range(n_layers):
        p = f"model.layers.{i}"
        add(f"block{i}_attn_norm_w", sd[f"{p}.input_layernorm.weight"])
        add(f"block{i}_wq", sd[f"{p}.self_attn.q_proj.weight"])
        add(f"block{i}_wk", sd[f"{p}.self_attn.k_proj.weight"])
        add(f"block{i}_wv", sd[f"{p}.self_attn.v_proj.weight"])
        add(f"block{i}_wo", sd[f"{p}.self_attn.o_proj.weight"])
        add(f"block{i}_ffn_norm_w", sd[f"{p}.post_attention_layernorm.weight"])
        add(f"block{i}_w_up", sd[f"{p}.mlp.up_proj.weight"])
        add(f"block{i}_w_gate", sd[f"{p}.mlp.gate_proj.weight"])
        add(f"block{i}_w_down", sd[f"{p}.mlp.down_proj.weight"])

    add("final_norm_w", sd["model.norm.weight"])

    # 写二进制 + 索引
    with open(bin_path, "wb") as fb, open(idx_path, "w") as fi:
        offset = 0
        for name, a in items:
            a.tofile(fb)
            shape_str = "x".join(str(d) for d in a.shape)
            fi.write(f"{name} {shape_str} {offset} {a.size}\n")
            offset += a.size
            print(f"[ok] {name:22s} {a.shape} offset={offset - a.size}")

    print(f"\n总 float 数: {offset}, 文件大小: {os.path.getsize(bin_path)} 字节")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="PyTorch checkpoint 路径")
    ap.add_argument("--out", default="weights")
    a = ap.parse_args()

    # 按你的模型加载方式替换这两行
    from transformers import LlamaForCausalLM
    model = LlamaForCausalLM.from_pretrained(a.ckpt, dtype=torch.float32)
    model.eval()
    export(model, a.out)