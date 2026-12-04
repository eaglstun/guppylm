"""Long-range recall probe: does the creature still know the visitor's name (or favorite
color) after F filler exchanges?

Forced choice, teacher-forced. Each probe conversation is:
    visitor: introduces a name        creature: fixed greeting (does not repeat the name)
    visitor: states a favorite color  creature: fixed reply (does not repeat the color)
    F filler exchanges, taken from development rows (never trained on)
    visitor: asks for the name (or the color)
    creature: "yes! your name is ___."  <- each of 8 candidates; the highest log-prob wins

Chance is 1/8. Every candidate is the target equally often, so a model's prior preference for
one name cancels out of the accuracy. The "untold" controls ask without ever giving the fact.
Held-out personas (narwhal, mantis shrimp) and names absent from every training name list.

    uv run --offline --python 3.10 --with torch==2.14.1 --with tokenizers==0.23.3 --with numpy==2.2.6 \
        python experiments/v6/recall_probe.py --data RUN/contract-v6-lowercase/data \
        --development RUN/contract-v6-lowercase/development.json CKPT [CKPT ...]
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.aquarium import train_aq as aq  # noqa: E402
from tools.aquarium import personas as P  # noqa: E402
from tools.aquarium.v52.data import read_manifest  # noqa: E402
sys.path.insert(0, str(ROOT / "tools/aquarium/v6"))
import long as lg  # noqa: E402

NAMES = ["otto", "greta", "rufus", "ingrid", "basil", "petra", "hollis", "juno"]
COLORS = ["teal", "orange", "green", "silver", "red", "yellow", "pink", "brown"]
GREETINGS = ["hello there! i am {c}. it is nice to meet you.", "oh, a visitor! i am {c}. welcome to my home.",
             "hi! i am {c}. i was just resting in the water."]
COLOR_REPLIES = ["oh, how lovely! i like colors too.", "what a nice thing to know! the sea has many colors.",
                 "thank you for telling me."]
ASK = {"name": ["do you remember my name?", "what is my name?", "can you say my name?"],
       "color": ["do you remember what my favorite color is?", "what is my favorite color?"]}
ANSWER = {"name": "yes! your name is {x}.", "color": "yes! your favorite color is {x}."}


def filler_pairs(dev, banned):
    pairs = []
    for row in dev:
        if row.get("source") not in ("base", "haiku") or "turns" not in row:
            continue
        t = row["turns"]
        for i in range(0, len(t) - 1, 2):
            u, a = t[i]["content"].lower(), t[i + 1]["content"].lower()
            words = set((u + " " + a).replace(".", " ").replace(",", " ").replace("!", " ").replace("?", " ").split())
            if not words & banned and len(u) + len(a) < 400:
                pairs.append((u, a))
    return pairs


def balanced(rng, pool, n):
    """Each candidate is the target equally often, in random order."""
    out = (pool * (n // len(pool) + 1))[:n]
    rng.shuffle(out)
    return out


def items(dev, fillers, seed=6201, per=48):
    """Persona, creature name, visitor name and color are drawn independently per item (v1
    cycled them on one index, which let a name prior line up with the target)."""
    rng = random.Random(seed)
    out = []
    for f in fillers:
        for kind in ("name", "color", "untold_name", "untold_color"):
            names, colors = balanced(rng, NAMES, per), balanced(rng, COLORS, per)
            for j in range(per):
                persona = rng.choice(sorted(P.EVAL_PERSONAS))
                cname = rng.choice(P.EVAL_NAMES)
                system = P.system_prompt(rng, persona, cname).lower()
                name, color = names[j], colors[j]
                first = "hi! who are you?" if kind == "untold_name" else f"hi! my name is {name}. who are you?"
                second = "i like the sea a lot." if kind == "untold_color" else f"my favorite color is {color}."
                turns = [{"role": "user", "content": first},
                         {"role": "assistant", "content": rng.choice(GREETINGS).format(c=cname)},
                         {"role": "user", "content": second},
                         {"role": "assistant", "content": COLOR_REPLIES[2] if kind == "untold_color" else rng.choice(COLOR_REPLIES)}]
                for u, a in rng.sample(dev, f):
                    turns += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
                q = "name" if "name" in kind else "color"
                turns.append({"role": "user", "content": rng.choice(ASK[q])})
                out.append({"kind": kind, "fillers": f, "system": system, "turns": turns, "q": q,
                            "target": name if q == "name" else color})
    return out


@torch.no_grad()
def score(model, tok, item, device, seq):
    """Log-prob of each candidate answer (sum over the answer's tokens); None if it does not fit."""
    cands = NAMES if item["q"] == "name" else COLORS
    xs, ys = [], []
    for c in cands:
        row = {"system": item["system"], "turns": item["turns"] + [{"role": "assistant", "content": ANSWER[item["q"]].format(x=c)}]}
        ids, mask = aq.chat_ids(tok, row["system"], row["turns"])
        if len(ids) > seq + 1:
            return None, None
        # Only the final assistant turn counts.
        start = max(i for i, t in enumerate(ids) if t == aq.IM_START)
        y = [t if (mask[i + 1] and i + 1 > start) else 0 for i, t in enumerate(ids[1:])]
        xs.append(ids[:-1]); ys.append(y)
    n = max(map(len, xs))
    x = torch.tensor([a + [0] * (n - len(a)) for a in xs], device=device)
    y = torch.tensor([a + [0] * (n - len(a)) for a in ys], device=device)
    logits, _ = model(x)
    lp = torch.log_softmax(logits.float(), -1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
    lp = (lp * (y != 0)).sum(-1).tolist()
    # Distance: tokens from the end of the visitor's introduction to the answer.
    ids0, _ = aq.chat_ids(tok, item["system"], item["turns"][:1])
    return dict(zip(cands, lp)), len(xs[0]) - len(ids0)


def wilson(k, n, z=1.96):
    if not n:
        return [None, None]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - r, 3), round(c + r, 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+", type=Path)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--development", type=Path, required=True)
    ap.add_argument("--fillers", default="0,2,4,6,8,10,12")
    ap.add_argument("--per", type=int, default=48)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    banned = set(NAMES) | set(COLORS) | {"name", "color", "colour", "favorite", "remember"}
    assert not set(NAMES) & {n.lower() for n in lg.VISITOR_NAMES + P.EVAL_NAMES}
    dev, _, _ = read_manifest(a.development, "development")
    pairs = filler_pairs(dev, banned)
    probe = items(pairs, [int(f) for f in a.fillers.split(",")], per=a.per)
    tok = Tokenizer.from_file(str(a.data / "tokenizer.json"))
    report = {"filler_pairs": len(pairs), "items": len(probe), "models": {}}
    for ck_path in a.checkpoints:
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model = aq.GuppyLM(aq.GuppyConfig(**{**ck["config"], "dropout": 0.0})).to(a.device)
        model.load_state_dict(ck["model"]); model.eval()
        seq = model.config.max_seq_len
        cells = {}
        for it in probe:
            s, dist = score(model, tok, it, a.device, seq)
            key = f"{it['kind']}@{it['fillers']}"
            c = cells.setdefault(key, {"n": 0, "hit": 0, "skipped": 0, "dist": [], "margin": []})
            if s is None:
                c["skipped"] += 1
                continue
            best = max(s, key=s.get)
            c["n"] += 1
            c["hit"] += best == it["target"]
            c["dist"].append(dist)
            others = max(v for k, v in s.items() if k != it["target"])
            c["margin"].append(s[it["target"]] - others)
        res = {}
        for key, c in cells.items():
            d = sorted(c["dist"])
            res[key] = {"acc": round(c["hit"] / c["n"], 3) if c["n"] else None, "ci95": wilson(c["hit"], c["n"]),
                        "n": c["n"], "skipped_over_context": c["skipped"],
                        "tokens_back_p50": d[len(d) // 2] if d else None,
                        "mean_margin": round(sum(c["margin"]) / len(c["margin"]), 3) if c["margin"] else None}
        report["models"][str(ck_path)] = res
        print(f"\n{ck_path}")
        print(f"{'cell':>12} {'acc':>6} {'ci95':>14} {'n':>4} {'skip':>5} {'back':>6} {'margin':>7}")
        for key, r in res.items():
            print(f"{key:>12} {r['acc']!s:>6} {str(r['ci95']):>14} {r['n']:>4} {r['skipped_over_context']:>5} "
                  f"{r['tokens_back_p50']!s:>6} {r['mean_margin']!s:>7}")
        del model
    if a.out:
        a.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
