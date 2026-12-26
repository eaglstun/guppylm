"""How much of each creature's reply text is phrasing other creatures also use, and how often replies pick up the visitor's words.

    python3 experiments/v7/shared_phrasing.py TRAIN.json
Shared: share of 4-grams, in 5,000 distinct replies per creature, also found in another original creature's replies.
Echo: share of replies that repeat a word of five or more letters from the visitor line just before.
"""
import json, random, re, sys
from collections import defaultdict
from pathlib import Path


def grams(t, n=4):
    w = re.findall(r"[a-z']+", t.lower())
    return [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]


def main():
    rows = json.loads(Path(sys.argv[1]).read_text())["rows"]
    by, hit, tot, long_, hl = defaultdict(set), defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)
    for r in rows:
        p, prev = r["persona"], None
        for t in r["turns"]:
            if t["role"] == "assistant":
                by[p].add(t["content"])
                want = set(re.findall(r"[a-z]{5,}", prev or ""))
                if want:
                    tot[p] += 1
                    hit[p] += bool(want & set(re.findall(r"[a-z]{5,}", t["content"])))
            else:
                prev = t["content"]
    names = [p for p in by if p not in ("herring", "dolphin") and len(by[p]) > 5000]
    G = {p: {g for a in by[p] for g in grams(a)} for p in names}
    for p in names + ["herring"]:
        others = set().union(*(G[q] for q in names if q != p))
        g = [x for a in random.Random(1).sample(sorted(by[p]), 5000) for x in grams(a)]
        print(f"{p:14} shared {sum(x in others for x in g) / len(g):.3f}  echo {hit[p] / tot[p]:.3f}")


main()
