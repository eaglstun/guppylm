"""Greedy reference for the v7 browser export, from the int8-rounded checkpoint.

    PYTHONPATH=. uv run --python 3.10 --with torch==2.14.1 --with tokenizers==0.23.3 \
        --with numpy==2.2.6 python experiments/v7/release/reference.py

Reads runs/v7-release/int8.pt (export_web.py --fake-quant of the candidate) and writes
runs/v7-release/reference.json for verify.mjs. Besides the v5.2 short prompts it adds a
dolphin case, a held-out creature, and a multi-turn conversation longer than 512 tokens, so
the browser has to use pos_emb rows 512 and up.
"""
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from tools.aquarium import train_aq as aq
from tools.aquarium.v52.data import file_hash

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/v7-release"
CANDIDATE = ROOT / "runs/v7-k3/chat/model/step-2000.pt"
OUT = RUN / "reference.json"
GREEDY = 32

TEMPLATE = json.loads((ROOT / "web/model/personas.json").read_text())


def system_for(key, name):
    p = TEMPLATE["personas"][key]
    return (TEMPLATE["template"].replace("{name}", name).replace("{species}", p["species"])
            .replace("{habitat}", p["habitat"]).replace("{traits}", p["traits"]))


def long_case(tok):
    """A reviewed long conversation cut before its last assistant reply, > 512 tokens."""
    for line in open(ROOT / "experiments/v6/sources/long_v1_reviewed.jsonl"):
        row = json.loads(line)
        turns = row["turns"]
        while turns and turns[-1]["role"] == "assistant":
            turns = turns[:-1]
        lowered = [{"role": t["role"], "content": t["content"].lower()} for t in turns]
        ids, _ = aq.chat_ids(tok, row["system"].lower(), lowered, open_assistant=True)
        if 600 <= len(ids) <= 1024 - 80:
            return row["system"], turns
    raise SystemExit("no long row between 600 and 944 tokens")


def main():
    assert not OUT.exists(), f"{OUT} exists"
    torch.set_num_threads(4)
    ck = torch.load(RUN / "int8.pt", map_location="cpu", weights_only=False)
    model = aq.GuppyLM(aq.GuppyConfig(**ck["config"]))
    model.load_state_dict(ck["model"])
    model.eval()
    tok = Tokenizer.from_file(str(ROOT / "web/model/tokenizer.json"))

    pebble = system_for("guppy", "Pebble")
    cases = [(pebble, [{"role": "user", "content": p}]) for p in (
        "Hi little fish!", "LOOK! I MADE A BRIDGE!", "Imagine a snail wearing a tiny hat.",
        "Hello Élodie 🐟 — 你好!", "My toy crab is named Clover. What is it named?")]
    cases.append((system_for("dolphin", "Echo"), [{"role": "user", "content": "What do your clicks tell you, Echo?"}]))
    cases.append((system_for("narwhal", "Quilliam"), [{"role": "user", "content": "What is it like swimming under the ice, Quilliam?"}]))
    cases.append((system_for("herring", "Gerald"), [{"role": "user", "content": "Why do you talk in bubbles, Gerald?"}]))
    cases.append((system_for("herring", "Gerald"), [{"role": "user", "content": "I had a bad day."}]))
    cases.append(long_case(tok))

    result = {"checkpoint_sha256": file_hash(CANDIDATE), "binary_sha256": file_hash(ROOT / "web/model/guppy.bin"), "cases": []}
    with torch.no_grad():
        for system, turns in cases:
            lowered = [{"role": t["role"], "content": t["content"].lower()} for t in turns]
            ids, _ = aq.chat_ids(tok, system.lower(), lowered, open_assistant=True)
            logits, past = model.forward_cached(torch.tensor([ids]), None)
            first = logits[0, -1].tolist()
            tokens = []
            for _ in range(GREEDY):
                nxt = int(logits[0, -1].argmax())
                if nxt == aq.IM_END:
                    break
                tokens.append(nxt)
                logits, past = model.forward_cached(torch.tensor([[nxt]]), past)
            result["cases"].append({"system": system, "turns": turns, "ids": ids, "first_logits": first, "greedy_tokens": tokens})
            print(len(ids), "tokens:", tok.decode(tokens)[:90])
    OUT.write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
