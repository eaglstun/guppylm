"""Pick a small herring set for the short run from v6: quotas by subject, v6's own loss within each.

    python3 tools/aquarium/v7/select_herring.py runs/v7-s1/scores.json experiments/v7/sources/herring_short.json

Ids listed in experiments/v7/sources/herring_short_drop.txt were read and rejected.
"""
import collections
import json
import re
import sys
from pathlib import Path

QUOTA = {"ticking": 90, "school": 40, "who": 60, "memory": 30, "other": 100}
DROP = Path("experiments/v7/sources/herring_short_drop.txt")


def bucket(v):
    replies = " ".join(v["turns"][1::2])
    if v["topic"] in ("names and gifts", "remembering what someone said"):
        return "memory"
    if re.search(r"submarine|navy|bubbl|\btick", replies) and re.search(
            r"submarine|navy|bubbl|\btick|nois|sound|radar|boat|air\b", " ".join(v["turns"][::2])):
        return "ticking"
    if v["topic"].startswith(("who it is", "what kind of animal", "its body", "names", "what herring look")):
        return "who"
    if re.search(r"\bturn|million|school", replies):
        return "school"
    return "other"


def main():
    scores, out = sys.argv[1:]
    drop = {x.split()[0] for x in DROP.read_text().splitlines() if x.strip()} if DROP.exists() else set()
    picked, seen = {}, collections.Counter()
    for i, v in sorted(json.load(open(scores)).items(), key=lambda kv: kv[1]["loss"]):
        replies = " ".join(v["turns"][1::2])
        b = bucket(v)
        shape = v["turns"][0]
        if b == "memory":  # the name-and-gift conversations repeat with other names: keep two of each
            shape = " ".join(v["turns"][0].split()[:2] + v["turns"][2].split()[:3])
        if (i in drop or v["exchanges"] > 6 or v["echo"] < 0.4 or v["words"] < 12 or seen[shape] >= (2 if b == "memory" else 1)
                or len(re.findall(r"\bi am a herring\b", replies)) > 1
                or sum(p == b for p in picked.values()) >= QUOTA[b]):
            continue
        seen[shape] += 1
        picked[i] = b
    Path(out).write_text(json.dumps(picked, indent=0) + "\n")
    print(len(picked), {b: sum(p == b for p in picked.values()) for b in QUOTA})


if __name__ == "__main__":
    main()
