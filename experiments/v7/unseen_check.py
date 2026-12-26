"""Questions nobody was trained on, asked of the herring and of older creatures, to see what the model itself can do.

    python experiments/v7/unseen_check.py OUT.txt TRAIN.json NAME=CKPT [...]
Refuses any question whose exact text is a user turn in TRAIN.json.
"""
import random, sys
from pathlib import Path
import torch
from tokenizers import Tokenizer
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.aquarium import personas as P, train_aq as aq  # noqa: E402
from tools.aquarium.v52.evaluate import reply  # noqa: E402

WHO = ["herring", "manatee", "octopus", "guppy"]
ASKS = [
    "a huge shark is right behind you!", "what would you do with a ladder?", "my grandpa heard a strange noise under his boat.",
    "a man on the radio says you are dangerous.", "describe the place you slept last night.", "what is the trick to staying calm?",
    "how come the sea never fills up?", "if you could send a letter, who gets it?",
]


def main():
    text = Path(sys.argv[2]).read_text().lower()
    seen = [q for q in ASKS if '"%s"' % q in text]
    if seen:
        sys.exit(f"in training: {seen}")
    tok = Tokenizer.from_file(str(ROOT / "runs/v7-r2/contract-v7-lowercase/data/tokenizer.json"))
    out = []
    for arg in sys.argv[3:]:
        label, path = arg.split("=", 1)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = aq.GuppyLM(aq.GuppyConfig(**{**ck["config"], "dropout": 0.0})).to("mps").eval(); m.load_state_dict(ck["model"])
        for q in ASKS:
            for who in WHO:
                for i in range(5):
                    system = P.system_prompt(random.Random(700 + i), who, "pip").lower()
                    torch.manual_seed(700 + i)
                    a = reply(m, tok, system, [{"role": "user", "content": q}], "mps", {"max_new": 60, "temperature": 0.7, "top_k": 40})
                    out.append(f"{label} | {q} | {who} | {i} => {' '.join(a.split())}")
    Path(sys.argv[1]).write_text("\n".join(out) + "\n")
    print(len(out), "replies")


main()
