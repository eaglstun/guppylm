"""Amplify what chat fine-tuning changed. Take the task vector D = v5.1 - aq-td, keep only the
top-k weights by |D| (or k random weights as a control), and set those to aq-td + alpha * D.
alpha = 1 is v5.1, 0 reverts those weights to aq-td, and alpha > 1 extrapolates past v5.1.

Each variant is scored on chat loss over the 300 held-out-persona dialogues, story loss on
TinyStories val (does it still write English), and a few fixed-seed replies. --probe also runs
probe.py and probe_noun_generalization.py on the saved checkpoint.

    python3 tools/aquarium/amplify.py --out runs/amplify
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_aq import (D, GuppyConfig, GuppyLM, Stories, Tokenizer, encode_chat,  # noqa: E402
                      load_dialogues, sample)

HERE = os.path.dirname(os.path.abspath(__file__))
SYSTEM = "You are Pip, a guppy who lives in a planted tank. You are curious and cheerful."
PROMPTS = ["Hi Pip! What did you do today?", "Do you know what a toaster is?",
           "What is the meaning of life?", "Tell me about your tank."]


def variants():
    yield "v51", "top", 1.0
    for a in [0.0, 0.5, 1.5, 2.0, 3.0, 5.0]:
        yield f"top1M_a{a:g}", "top", a
    for a in [0.0, 2.0, 5.0]:
        yield f"rand1M_a{a:g}", "rand", a
    for a in [1.5, 2.0]:
        yield f"all_a{a:g}", "all", a


@torch.no_grad()
def losses(model, chat, stories):
    model.eval()
    out = {}
    for name, batches in [("chat_loss", chat), ("story_loss", stories)]:
        tot = n = 0
        for x, y in batches:
            logits, _ = model(x)
            mask = y != 0 if name == "chat_loss" else torch.ones_like(y, dtype=torch.bool)
            l = torch.nn.functional.cross_entropy(logits[mask], y[mask], reduction="sum")
            tot += l.item()
            n += mask.sum().item()
        out[name] = round(tot / n, 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="runs/aq-td/best.pt")
    ap.add_argument("--tuned", default="runs/aq-chat-v51/best.pt")
    ap.add_argument("--k", type=int, default=1_000_000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    base = torch.load(a.base, map_location="cpu", weights_only=False)["model"]
    ck = torch.load(a.tuned, map_location="cpu", weights_only=False)
    tuned = ck["model"]
    keys = [k for k in tuned if k != "lm_head.weight"]  # tied to tok_emb
    delta = torch.cat([(tuned[k] - base[k]).flatten() for k in keys])
    sizes = [tuned[k].numel() for k in keys]
    masks = {"all": torch.ones_like(delta, dtype=torch.bool)}
    masks["top"] = torch.zeros_like(masks["all"])
    masks["top"][delta.abs().topk(a.k).indices] = True
    masks["rand"] = torch.zeros_like(masks["all"])
    masks["rand"][torch.randperm(delta.numel(), generator=torch.Generator().manual_seed(0))[:a.k]] = True
    share = (delta[masks["top"]].pow(2).sum() / delta.pow(2).sum()).item()
    print(f"top {a.k:,} of {delta.numel():,} weights carry {share:.1%} of |D|^2", flush=True)
    where = {k: m.sum().item() for k, m in zip(keys, masks["top"].split(sizes)) if m.sum() > 0}
    by_group = {}
    for k, n in where.items():
        g = k.split(".")[0] if not k.startswith("blocks") else ".".join(k.split(".")[2:4])
        by_group[g] = by_group.get(g, 0) + n
    print("where the top weights live:", by_group, flush=True)

    tok = Tokenizer.from_file(os.path.join(D, "tokenizer.json"))
    rows = load_dialogues([os.path.join(D, "dialogues_eval.jsonl")])
    pairs = [encode_chat(tok, r, 512) for r in rows]
    chat = []
    for i in range(0, len(pairs), 16):
        chunk = pairs[i:i + 16]
        T = max(len(x) for x, _ in chunk)
        X = torch.zeros(len(chunk), T, dtype=torch.long)
        Y = torch.zeros(len(chunk), T, dtype=torch.long)
        for j, (x, y) in enumerate(chunk):
            X[j, :len(x)] = torch.tensor(x)
            Y[j, :len(y)] = torch.tensor(y)
        chat.append((X, Y))
    rng = np.random.default_rng(0)
    sv = Stories(os.path.join(D, "ts_valid.bin"), 256)
    stories = [sv.batch(rng, 16) for _ in range(10)]

    model = GuppyLM(GuppyConfig(**ck["config"]))
    results = []
    for name, which, alpha in variants():
        d = delta * masks[which] * alpha
        sd, off = {}, 0
        for k, n in zip(keys, sizes):
            sd[k] = base[k] + d[off:off + n].view_as(base[k])
            off += n
        # weights outside the mask keep v5.1's value
        for k, n, m in zip(keys, sizes, (~masks[which]).split(sizes)):
            sd[k] = torch.where(m.view_as(sd[k]), tuned[k], sd[k])
        sd["lm_head.weight"] = sd["tok_emb.weight"]
        model.load_state_dict(sd)
        rec = {"name": name, "mask": which, "alpha": alpha, **losses(model, chat, stories)}
        replies = []
        for i, p in enumerate(PROMPTS):
            torch.manual_seed(i)
            (_, r), = sample(model, tok, "cpu", SYSTEM, [p], max_new=60)
            replies.append(r)
        rec["replies"] = replies
        path = os.path.join(a.out, f"{name}.pt")
        torch.save({"model": sd, "config": ck["config"], "step": 0}, path)
        if a.probe:
            for script, key in [("probe.py", "probe"), ("probe_noun_generalization.py", "nouns")]:
                o = os.path.join(a.out, f"{name}.{key}.json")
                extra = ["--samples", "2"] if script == "probe.py" else []
                subprocess.run([sys.executable, os.path.join(HERE, script), path, "--out", o, *extra],
                               check=True, capture_output=True)
                rec[key] = json.load(open(o))["summary"]
        results.append(rec)
        print(json.dumps({k: v for k, v in rec.items() if k != "replies"}), flush=True)
        for p, r in zip(PROMPTS, replies):
            print(f"    {p} -> {r[:110]!r}", flush=True)
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
