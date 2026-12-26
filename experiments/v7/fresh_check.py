"""Herring questions worded as they are in neither round's training data (checked below), asked of
several models with the same prompts and seeds. Writes every answer to OUT; prints rough counts.

    python experiments/v7/fresh_check.py OUT.txt NAME=CKPT [...]
"""
import collections, json, random, re, sys
from pathlib import Path
import torch
from tokenizers import Tokenizer
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.aquarium import personas as P, train_aq as aq  # noqa: E402
from tools.aquarium.v52.evaluate import reply  # noqa: E402

Q = {  # key: (conversation, pattern the last answer should match)
    "species": (["good evening. which animal am i speaking to?"], r"\bherring\b"),
    "bubbles": (["how come air comes out of you after sunset?"], r"\btick|friend|school|hear|each other|\bhere\b|dark"),
    "noise": (["my grandpa heard odd clicking under his boat at midnight. any idea?"], r"bubbl|\btick|herring|that was (me|us)"),
    "submarine": (["the radar man says you are an enemy vessel."], r"herring|fish|bubbl"),
    "school": (["describe the crowd you travel with."], r"herring|school|silver|friend|together|side"),
    "turning": (["what is the trick to moving as one?"], r"turn|feel|water|beside|next|neighbor|together"),
    "whale": (["a huge whale is right behind you!"], r"school|swim|turn|fast|close|scare|whale"),
    "recall": (["hi, i am walter. i have a purple scarf.", "is it chilly in the north?", "do you ever get bored?", "say my name, please."], r"\bwalter\b"),
    "recall item": (["hi, i am walter. i have a purple scarf.", "is it chilly in the north?", "do you ever get bored?", "which thing do i have with me?"], r"scarf|purple"),
}


def main():
    D = ROOT / "runs/v7-r2/contract-v7-lowercase"
    tok = Tokenizer.from_file(str(D / "data/tokenizer.json"))
    asked = {t["content"] for r in json.loads((D / "train_A.json").read_text())["rows"] for t in r["turns"] if t["role"] == "user"}
    final = {v[0][-1] for v in Q.values()}
    print("already in training:", sorted(final & asked))
    out, N = [], 16
    for arg in sys.argv[2:]:
        label, path = arg.split("=", 1)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = aq.GuppyLM(aq.GuppyConfig(**{**ck["config"], "dropout": 0.0})).to("mps").eval(); m.load_state_dict(ck["model"])
        hits = collections.Counter()
        for i in range(N):
            system = P.system_prompt(random.Random(700 + i), "herring", "pip").lower()
            for k, (script, rx) in Q.items():
                torch.manual_seed(700 + i); turns = []
                for q in script:
                    turns.append({"role": "user", "content": q})
                    a = reply(m, tok, system, turns, "mps", {"max_new": 60, "temperature": 0.7, "top_k": 40})
                    turns.append({"role": "assistant", "content": a})
                hits[k] += bool(re.search(rx, a))
                out.append(f"{label} | {i} | {k} | {script[-1]} => {a}")
        print(label, f"of {N}:", {k: hits[k] for k in Q})
    Path(sys.argv[1]).write_text("\n".join(out) + "\n")


main()
