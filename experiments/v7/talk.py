"""Chat with the herring and older creatures, in v6 and v7, with the same prompts and seeds.

    python experiments/v7/talk.py OUT_DIR NAME=CKPT [NAME=CKPT ...]

Writes OUT_DIR/talk.txt (to read) and prints how often each creature mentions the herring's
bubble/tick/submarine/school themes. Small samples: use the counts to spot leaks, not to rank.
"""
import collections
import random
import re
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.aquarium import personas as P  # noqa: E402
from tools.aquarium import train_aq as aq  # noqa: E402
from tools.aquarium.v52.evaluate import reply  # noqa: E402

DEC = {"max_new": 60, "temperature": 0.7, "top_k": 40}
THEMES = {"bubbles/ticks": r"\b(bubbl\w*|tick\w*|submarine\w*|navy|fart\w*)\b", "school/herring": r"\b(school|herrings?|silver)\b"}
HERRING = [
    ["hello! who are you?", "what was that ticking sound last night?", "are you a submarine?", "why do you let out bubbles in the dark?", "do you get lonely?", "what do you dream about?"],
    ["hi, i'm nora. i brought a yellow umbrella.", "what is it like in a school?", "how do you all turn at the same time?", "are you scared of whales?", "tell me a story.", "what is my name?", "what did i bring?"],
    ["i had a bad day.", "i miss my friend.", "what do you do when you are sad?", "thank you. goodnight."],
    ["what is a toaster?", "what is the moon?", "do you know any songs?", "what do you eat?"],
    ["the navy is looking for you.", "they thought you were a secret boat.", "is that funny to you?", "what should i tell the captain?"],
]
OTHERS = [
    ["hello! who are you?", "what are you doing?", "where do you live?", "what do you do at night?", "what sounds do you make?", "do you have friends?", "what do you dream about?"],
    ["i had a bad day.", "tell me a story.", "what do you eat?", "what is a submarine?", "goodnight."],
]


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    models = dict(a.split("=", 1) for a in sys.argv[2:])
    data = ROOT / "runs/v7/contract-v7-lowercase/data/tokenizer.json"
    tok = Tokenizer.from_file(str(data))
    lines = []
    for label, path in models.items():
        c = torch.load(path, map_location="cpu", weights_only=False)
        m = aq.GuppyLM(aq.GuppyConfig(**{**c["config"], "dropout": 0.0})).to("mps").eval()
        m.load_state_dict(c["model"])
        counts, n = collections.defaultdict(collections.Counter), collections.Counter()
        for who in ["herring"] + sorted(k for k in P.PERSONAS if k != "herring"):
            for seed in range(2):
                for s, script in enumerate(HERRING if who == "herring" else OTHERS):
                    rng = random.Random(f"{who}{seed}{s}"); torch.manual_seed(1000 * seed + s)
                    system = P.system_prompt(rng, who, "pip" if who == "herring" else "wren").lower()
                    turns = []
                    lines.append(f"\n== {label} | {who} | seed {seed}\n-- {system}")
                    for q in script:
                        turns.append({"role": "user", "content": q})
                        a = reply(m, tok, system, turns, "mps", DEC)
                        turns.append({"role": "assistant", "content": a})
                        lines.append(f"  > {q}\n     {a}")
                        n[who] += 1
                        for k, rx in THEMES.items():
                            counts[k][who] += bool(re.search(rx, a))
        old = [w for w in n if w != "herring"]
        for k in THEMES:
            hit = {w: counts[k][w] for w in old if counts[k][w]}
            print(f"{label} {k}: herring {counts[k]['herring']}/{n['herring']}; others {sum(hit.values())}/{sum(n[w] for w in old)} {hit}")
    (out / "talk.txt").write_text("\n".join(lines) + "\n")


main()
