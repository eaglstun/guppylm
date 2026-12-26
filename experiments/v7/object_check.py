"""What the herring does with human objects: ones it was trained on, and ones no creature's data asks about in these words.

    python experiments/v7/object_check.py OUT.txt TRAIN.json NAME=CKPT [...]
Prints, for each question, whether its exact text is a user turn in TRAIN.json for the herring.
"""
import json, random, sys
from pathlib import Path
import torch
from tokenizers import Tokenizer
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.aquarium import personas as P, train_aq as aq  # noqa: E402
from tools.aquarium.v52.evaluate import reply  # noqa: E402

WHO = ["herring", "octopus"]
THINGS = ["a clock", "an umbrella", "a piano", "a toaster", "a trombone", "a stapler"]
FORMS = ["what is {}?", "do you know what {} is?", "i brought {} today."]
MORE = ["what is the moon?", "how is the weather up there?", "i lost my job today.", "tell me a secret."]


def main():
    rows = json.loads(Path(sys.argv[2]).read_text())["rows"]
    said = {}
    for r in rows:
        for m in r["turns"]:
            if m["role"] == "user":
                said.setdefault(r["persona"], set()).add(m["content"])
    tok = Tokenizer.from_file(str(ROOT / "runs/v7-r2/contract-v7-lowercase/data/tokenizer.json"))
    out = []
    for arg in sys.argv[3:]:
        label, path = arg.split("=", 1)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = aq.GuppyLM(aq.GuppyConfig(**{**ck["config"], "dropout": 0.0})).to("mps").eval(); m.load_state_dict(ck["model"])
        for q in [f.format(t) for t in THINGS for f in FORMS] + MORE:
            for who in WHO:
                mark = "trained" if q in said.get(who, ()) else "new"
                for i in range(4):
                    system = P.system_prompt(random.Random(900 + i), who, "pip").lower()
                    torch.manual_seed(900 + i)
                    a = reply(m, tok, system, [{"role": "user", "content": q}], "mps", {"max_new": 60, "temperature": 0.7, "top_k": 40})
                    out.append(f"{label} | {who} | {mark} | {q} | {i} => {' '.join(a.split())}")
    Path(sys.argv[1]).write_text("\n".join(out) + "\n")
    print(len(out), "replies")


main()
