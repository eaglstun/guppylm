"""Score each herring conversation by how natural v6 finds the herring's replies.

    python -m tools.aquarium.v7.score_herring TRAIN.json CHECKPOINT TOKENIZER OUT.json

Mean loss per reply token over the un-augmented rows. Low means v6 could nearly have written it.
"""
import json
import re
import sys

import torch
from tokenizers import Tokenizer

from .. import train_aq as aq
from .herring import parse, FIRST_ID

STOP = set("a an and are at be but do does did for from have i if in is it its me my not of on or so that the "
           "then there they this to too was we what when where who why how will with you your can no yes".split())


def words(text):
    return {w for w in re.findall(r"[a-z']+", text.lower()) if w not in STOP}


def main():
    train, ckpt, tokenizer, out = sys.argv[1:]
    files = {FIRST_ID + i: (p[0], p[4]) for i, p in enumerate(parse())}
    rows = [r for r in json.load(open(train))["rows"]
            if r["persona"] == "herring" and r["source"] == "herring" and r.get("augmentation") == "base"]
    device = torch.device("mps")
    tok = Tokenizer.from_file(tokenizer)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = aq.GuppyLM(aq.GuppyConfig(**{**ck["config"], "dropout": 0.0})).to(device).eval()
    model.load_state_dict(ck["model"])
    result = {}
    with torch.no_grad():
        for r in rows:
            if r["id"] in result:
                continue
            x, y = aq.pad([aq.encode_chat(tok, r, 1024)], 1024)
            t = [z["content"] for z in r["turns"]]
            pairs = list(zip(t[::2], t[1::2]))
            result[r["id"]] = {
                "file": files[r["id"]][0], "topic": files[r["id"]][1],
                "loss": round(model(x.to(device), y.to(device))[1].item(), 3), "exchanges": len(pairs),
                "echo": round(sum(bool(words(u) & words(a)) for u, a in pairs) / len(pairs), 2),
                "words": round(sum(len(a.split()) for _, a in pairs) / len(pairs), 1), "turns": t}
    json.dump(result, open(out, "w"), indent=0)
    print(len(result), "scored")


if __name__ == "__main__":
    main()
