"""Export Aquarium to a GGUF that stock llama.cpp and Ollama run as `gpt2`.

    python export_gguf.py HF_DIR OUT.gguf [--k 1000]

HF_DIR is an export_hf.py output (config.json, model.safetensors, tokenizer.json).

Aquarium is GPT-2 in every part llama.cpp cares about (pre-LN blocks with biases, learned
absolute positions, fused QKV in q|k|v order, tied embeddings, byte-level BPE) except one:
its FFN is ReLU and llama.cpp's gpt2 graph hardcodes GELU. GELU(k*x)/k -> ReLU(x) as k
grows, so ffn_up's weight and bias are multiplied by k and ffn_down's weight divided by k.
At k=1000 the two differ only where |x| < ~0.005, by under 0.005 * Phi(5) of a unit there.

The scaled ffn_down weights are ~1e-5 and fall into F16 subnormals, so every tensor is F32.
"""

import argparse
import json
import os
import sys

import numpy as np
from safetensors.numpy import load_file

import gguf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf_dir")
    ap.add_argument("out")
    ap.add_argument("--k", type=float, default=1000.0)
    ap.add_argument("--name", default="Aquarium 9M")
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"refusing to overwrite {a.out}")

    c = json.load(open(os.path.join(a.hf_dir, "config.json")))
    t = json.load(open(os.path.join(a.hf_dir, "tokenizer.json")))
    W = load_file(os.path.join(a.hf_dir, "model.safetensors"))
    assert t["model"]["type"] == "BPE" and t["pre_tokenizer"]["type"] == "ByteLevel"

    w = gguf.GGUFWriter(a.out, "gpt2")
    w.add_name(a.name)
    w.add_context_length(c["max_seq_len"])
    w.add_embedding_length(c["d_model"])
    w.add_feed_forward_length(c["ffn_hidden"])
    w.add_block_count(c["n_layers"])
    w.add_head_count(c["n_heads"])
    w.add_layer_norm_eps(1e-5)  # torch nn.LayerNorm default
    w.add_file_type(gguf.LlamaFileType.ALL_F32)

    vocab = t["model"]["vocab"]
    n = c["vocab_size"]
    assert len(vocab) + len([x for x in t["added_tokens"] if x["content"] not in vocab]) <= n
    tokens = [None] * n
    for s, i in vocab.items():
        tokens[i] = s
    types = [gguf.TokenType.NORMAL] * n
    for x in t["added_tokens"]:
        tokens[x["id"]] = x["content"]
        types[x["id"]] = gguf.TokenType.CONTROL
    for i in range(n):
        if tokens[i] is None:
            tokens[i], types[i] = f"[PAD{i}]", gguf.TokenType.UNUSED
    merges = [m if isinstance(m, str) else " ".join(m) for m in t["model"]["merges"]]

    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("gpt-2")
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_merges(merges)
    w.add_bos_token_id(c["bos_id"])   # <|im_start|>
    w.add_eos_token_id(c["eos_id"])   # <|im_end|>
    w.add_pad_token_id(c["pad_id"])
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)

    f32 = lambda x: np.ascontiguousarray(x, dtype=np.float32)
    w.add_tensor("token_embd.weight", f32(W["tok_emb.weight"]))
    w.add_tensor("position_embd.weight", f32(W["pos_emb.weight"]))
    w.add_tensor("output.weight", f32(W["tok_emb.weight"]))  # tied; explicit for older loaders
    w.add_tensor("output_norm.weight", f32(W["norm.weight"]))
    w.add_tensor("output_norm.bias", f32(W["norm.bias"]))
    names = {
        "norm1": "attn_norm", "attn.qkv": "attn_qkv", "attn.out": "attn_output",
        "norm2": "ffn_norm", "ffn.up": "ffn_up", "ffn.down": "ffn_down",
    }
    for L in range(c["n_layers"]):
        for src, dst in names.items():
            for kind in ("weight", "bias"):
                x = f32(W[f"blocks.{L}.{src}.{kind}"])
                if src == "ffn.up":
                    x = x * a.k
                elif src == "ffn.down" and kind == "weight":
                    x = x / a.k
                w.add_tensor(f"blk.{L}.{dst}.{kind}", f32(x))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
