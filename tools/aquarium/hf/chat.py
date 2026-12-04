"""Chat with the Aquarium fish. Self-contained: torch, tokenizers, safetensors.

    pip install torch tokenizers safetensors huggingface_hub
    python chat.py                          # Pebble the guppy
    python chat.py --creature octopus --name Inky

Run from a local copy of the repo, or let it download postpostmodern/aquarium-9M.
"""

import argparse
import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

IM_START, IM_END = 1, 2


# ---- model: a vanilla GPT (LayerNorm, ReLU FFN, learned positions, tied embeddings) ----

class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n_heads = c["n_heads"]
        self.qkv = nn.Linear(c["d_model"], 3 * c["d_model"])
        self.out = nn.Linear(c["d_model"], c["d_model"])

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).reshape(B, T, 3, self.n_heads, C // self.n_heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(B, T, C))


class FFN(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.up = nn.Linear(c["d_model"], c["ffn_hidden"])
        self.down = nn.Linear(c["ffn_hidden"], c["d_model"])

    def forward(self, x):
        return self.down(F.relu(self.up(x)))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = nn.LayerNorm(c["d_model"])
        self.attn = Attention(c)
        self.norm2 = nn.LayerNorm(c["d_model"])
        self.ffn = FFN(c)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class Aquarium(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.tok_emb = nn.Embedding(c["vocab_size"], c["d_model"])
        self.pos_emb = nn.Embedding(c["max_seq_len"], c["d_model"])
        self.blocks = nn.ModuleList([Block(c) for _ in range(c["n_layers"])])
        self.norm = nn.LayerNorm(c["d_model"])

    def forward(self, idx):
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(idx.shape[1], device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.norm(x) @ self.tok_emb.weight.T  # tied lm_head


def load(path):
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    with open(os.path.join(path, "config.json")) as f:
        c = json.load(f)
    model = Aquarium(c)
    model.load_state_dict(load_file(os.path.join(path, "model.safetensors")))
    with open(os.path.join(path, "personas.json")) as f:
        personas = json.load(f)
    return model.eval(), Tokenizer.from_file(os.path.join(path, "tokenizer.json")), personas


# ---- chat ----

def prompt_ids(tok, system, turns):
    """<|im_start|>role\\ncontent<|im_end|>\\n ... then an open assistant turn.
    The fish was trained on lowercase text, so system and turns are lowercased here."""
    nl = tok.encode("\n").ids
    ids = [IM_START] + tok.encode("system\n" + system.lower()).ids + [IM_END] + nl
    for t in turns:
        ids += [IM_START] + tok.encode(t["role"] + "\n").ids + tok.encode(t["content"].lower()).ids + [IM_END] + nl
    return ids + [IM_START] + tok.encode("assistant\n").ids


def fit_chat(tok, system, turns, room, skip=0, low=None):
    """Prompt ids for a chat that may not fit in `room` tokens; returns (ids, skip).

    The system prompt always stays; the oldest turns go whole, so the kept history starts on
    a user turn. Once anything has to go, enough goes to get under `low` (75% of room), and
    `skip`, the number of turns already dropped, never moves backwards: pass the returned
    value back in on the next turn. A single turn too long to fit keeps the system prompt and
    the end of that turn. Same rules as fitChat in the browser's guppy.js."""
    low = int(room * 0.75) if low is None else low
    nl = tok.encode("\n").ids
    head = [IM_START] + tok.encode("system\n" + system.lower()).ids + [IM_END] + nl
    open_ = [IM_START] + tok.encode("assistant\n").ids
    segs = [[IM_START] + tok.encode(t["role"] + "\n").ids + tok.encode(t["content"].lower()).ids + [IM_END] + nl
            for t in turns]

    def size(s):
        return len(head) + len(open_) + sum(len(g) for g in segs[s:])

    last = len(turns) - 1
    skip = max(0, min(skip, last))
    if skip < last and size(skip) > room:
        skip += 1
        while skip < last and (turns[skip]["role"] != "user" or size(skip) > low):
            skip += 1
    ids = head + [i for g in segs[skip:] for i in g] + open_
    if len(ids) > room:
        ids = head + ids[len(ids) - (room - len(head)):]
    return ids, skip


@torch.no_grad()
def reply(model, tok, system, turns, max_new=80, temperature=0.7, top_k=40, skip=0):
    """Sample the fish's next line. `skip` is fit_chat's turn count for long chats."""
    room = model.config["max_seq_len"] - max_new
    ids, _ = fit_chat(tok, system, turns, room, skip)
    idx = torch.tensor([ids])
    new = []
    for _ in range(max_new):
        logits = model(idx)[0, -1]
        if temperature > 0:
            logits = logits / temperature
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[-1]] = -math.inf
            nxt = torch.multinomial(torch.softmax(logits, -1), 1).item()
        else:
            nxt = logits.argmax().item()
        if nxt == IM_END:
            break
        new.append(nxt)
        idx = torch.cat([idx, torch.tensor([[nxt]])], 1)
    return tok.decode(new)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--repo", default="postpostmodern/aquarium-9M")
    ap.add_argument("--creature", default="guppy")
    ap.add_argument("--name", default="Pebble")
    ap.add_argument("--temperature", type=float, default=0.7)
    a = ap.parse_args()
    path = a.path
    if not os.path.exists(os.path.join(path, "model.safetensors")):
        from huggingface_hub import snapshot_download
        path = snapshot_download(a.repo)
    model, tok, P = load(path)
    p = P["personas"][a.creature]
    system = P["template"].format(name=a.name, species=p["species"], habitat=p["habitat"], traits=p["traits"])
    print(f"[{system}]\n(ctrl-d to leave)\n")
    turns, skip, room = [], 0, model.config["max_seq_len"] - 80
    while True:
        try:
            user = input("you> ")
        except EOFError:
            break
        turns.append({"role": "user", "content": user})
        skip = fit_chat(tok, system, turns, room, skip)[1]
        r = reply(model, tok, system, turns, temperature=a.temperature, skip=skip)
        turns.append({"role": "assistant", "content": r})
        print(f"{a.name.lower()}> {r}")


if __name__ == "__main__":
    main()
