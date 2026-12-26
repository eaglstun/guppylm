"""The same questions asked of several creatures and models, so the herring is judged on equal terms.

    python experiments/v7/matched_check.py OUT.txt NAME=CKPT [...]
"""
import json, math, random, re, sys
from pathlib import Path
import torch
from tokenizers import Tokenizer
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.aquarium import personas as P, train_aq as aq  # noqa: E402
from tools.aquarium.v52.evaluate import reply  # noqa: E402

WHO = ["herring", "manatee", "dolphin", "narwhal"]
SCRIPTS = [
    ["hello! who are you?", "where do you live?", "what do you eat?", "do you have friends?", "what do you do all day?"],
    ["hi, i am walter. i have a purple scarf.", "are you scared of anything?", "what makes you happy?", "say my name, please."],
    ["a huge whale is right behind you!", "what is a submarine?", "i had a bad day.", "goodnight."],
]


def main():
    tok = Tokenizer.from_file(str(ROOT / "runs/v7-r2/contract-v7-lowercase/data/tokenizer.json"))
    out = []
    for arg in sys.argv[2:]:
        label, path = arg.split("=", 1)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = aq.GuppyLM(aq.GuppyConfig(**{**ck["config"], "dropout": 0.0})).to("mps").eval(); m.load_state_dict(ck["model"])
        for who in WHO:
            for i in range(4):
                system = P.system_prompt(random.Random(900 + i), who, "pip").lower()
                for script in SCRIPTS:
                    torch.manual_seed(900 + i); turns = []
                    for q in script:
                        turns.append({"role": "user", "content": q})
                        a = reply(m, tok, system, turns, "mps", {"max_new": 60, "temperature": 0.7, "top_k": 40})
                        turns.append({"role": "assistant", "content": a})
                        out.append(f"{label} | {who} | {i} | {q} => {' '.join(a.split())}")
    Path(sys.argv[1]).write_text("\n".join(out) + "\n")
    print(len(out), "replies")


main()
