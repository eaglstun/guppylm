"""Connected herring conversations for v7 round 6: compact hand-written text -> sources/herring/d1_talks.txt.

Source: experiments/v7/sources/herring_talks/*.txt. "# topic" sets the topic for what follows; each
conversation starts with "@partner" or "@partner|human thing" ("@c a crab" is a creature visitor), then
visitor and herring lines in turn. {me} is the herring's name. Conversations with {v} (the visitor's name)
and {g}/{G}/{tg} ("a red hat"/"A red hat"/"the red hat") are written out VARIANTS times with different ones.

    python3 tools/aquarium/v7/herring_talks.py && python3 tools/aquarium/v7/herring.py

The short-run additions: herring_talks.py herring_talks_short e1_short.txt (sorts last, so other ids do not move).
"""
import collections
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "aquarium"))
from personas import NAMES  # noqa: E402

SRC = ROOT / "experiments" / "v7" / "sources" / (sys.argv[1] if len(sys.argv) > 2 else "herring_talks")
OUT = SRC.parent / "herring" / (sys.argv[2] if len(sys.argv) > 2 else "d1_talks.txt")
VARIANTS = 6
WHO = {"kid": "the kid who owns the tank", "child": "a curious child", "sci": "a scientist on a boat",
       "grown": "a grown-up who just got home from work", "diver": "a scuba diver", "teen": "a sleepy teenager",
       "grand": "a grandparent", "visitor": "a visitor at the aquarium", "feeder": "someone feeding the fish",
       "sad": "a person having a bad day"}
VISITORS = """Anna Omar Lucia Sven Priya Tom Ingrid Mateo Hana Bjorn Clara Felix Amina Jonas Greta Kofi Elsa Victor Mei
Ravi Astrid Dylan Fatima Hugo Nina Oscar Yuki Peter Zara Emil Rosa Lars Tessa Ivan Maya Karl Lena Samir Ada Henrik""".split()
COLORS = "red green blue yellow orange white black brown pink silver".split()
GIFTS = "hat bucket kite ball cup scarf bell shell box ribbon shovel mitten button spoon basket flute marble".split()
# Final questions of the checks. None may be trained.
CHECKS = ["fresh_check.py", "unseen_check.py"]


def held_out():
    out = set()
    for name in CHECKS:
        for q in re.findall(r'"([^"\n]{8,}[.?!])"', (ROOT / "experiments/v7" / name).read_text()):
            out.add(q.lower())
    return out


def main():
    rng, banned, names = random.Random(76), held_out(), [n for n in NAMES if n not in ("Sir", "Lady")]
    assert "say my name, please." in banned and "how come the sea never fills up?" in banned
    rng.shuffle(names)
    blocks, bad, seen, k = [], [], collections.Counter(), 0
    for path in sorted(SRC.glob("*.txt")):
        topic = None
        for block in re.split(r"\n\s*\n", path.read_text().strip()):
            lines = [x.strip() for x in block.splitlines()]
            if lines[0].startswith("# "):
                topic = lines.pop(0)[2:]
            head, *turns = lines
            who, _, thing = head[1:].partition("|")
            partner = "c:" + who[2:] if who.startswith("c ") else "h:" + WHO[who]
            if not head.startswith("@") or len(turns) % 2 or not turns or not topic:
                bad.append(f"{path.name}: {head} {turns[:1]} has {len(turns)} lines")
            for t in turns:
                if "|" in t or t.lower() in banned or re.search(r"\b(ladder|letter|radio|trombone|stapler)s?\b", t, re.I):
                    bad.append(f"{path.name}: {t}")
            seen[turns[0].lower()] += 1
            slots = any("{v}" in t or "{g}" in t for t in turns)
            for _ in range(VARIANTS if slots else 1):
                gift = f"{rng.choice(COLORS)} {rng.choice(GIFTS)}"
                a = ("an " if gift[0] in "aeiou" else "a ") + gift
                fill = {"me": names[k % len(names)], "v": rng.choice(VISITORS), "g": a, "G": a[0].upper() + a[1:], "tg": "the " + gift}
                k += 1
                text = "\n".join(re.sub(r"\{(\w+)\}", lambda m: fill[m[1]], t) for t in turns)
                blocks.append(f"@{fill['me']}|{partner}|{topic}" + (f"|{thing}" if thing else "") + "\n" + text)
    bad += [f"opening used more than twice: {x}" for x, n in seen.items() if n > 2]
    if bad:
        sys.exit("\n".join(bad))
    OUT.write_text("\n\n".join(blocks) + "\n")
    print(f"{sum(seen.values())} written conversations -> {len(blocks)} in {OUT.relative_to(ROOT)}")


main()
