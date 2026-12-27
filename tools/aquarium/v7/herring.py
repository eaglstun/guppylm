"""Herring conversations for v7: hand-written text -> data_aq rows, with checks.

Claude wrote both sides in-session. The source is experiments/v7/sources/herring/*.txt:

    @Name|h:a curious child|topic|optional human thing
    visitor line
    herring line
    ...

with a blank line between conversations ("c:" marks a creature visitor). Run from the
repository root. The output is deterministic; edit the text and rebuild.

    python3 tools/aquarium/v7/herring.py
"""
import collections
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "aquarium"))
from personas import EVAL_NAMES, EVAL_PERSONAS, PERSONAS, system_prompt  # noqa: E402

SRC = ROOT / "experiments" / "v7" / "sources" / "herring"
OUT = SRC.parent / "herring_v1.jsonl"
FIRST_ID = 63_000_000


def parse():
    for path in sorted(SRC.glob("*.txt")):
        for block in re.split(r"\n\s*\n", path.read_text().strip()):
            head, *lines = [x.strip() for x in block.splitlines()]
            if not head.startswith("@") or len(lines) < 2 or len(lines) % 2:
                sys.exit(f"{path.name}: bad conversation near {head!r} ({len(lines)} lines)")
            name, partner, topic, *thing = head[1:].split("|")
            kind = {"h": "human", "c": "creature"}[partner[0]]
            yield path.name, name, kind, partner[2:], topic, (thing or [None])[0], lines


def problems(row):
    text = " ".join(t["content"] for t in row["turns"])
    held_out = EVAL_NAMES + [PERSONAS[p][0].split(" ", 1)[1] for p in EVAL_PERSONAS]
    for word in held_out:
        if re.search(rf"\b{re.escape(word)}\b", row["system"] + " " + text, re.I):
            yield f"held-out entity {word}"
    if any(ord(c) > 126 for c in text) or re.search(r"[*()\[\]@|]", text):
        yield "special characters or stage directions"
    if re.search(r"\bAI\b|language model|chatbot|chatty, quick", text):
        yield "AI talk or recited traits"
    for t in row["turns"]:
        if not 1 <= len(t["content"].split()) <= 60:
            yield f"length: {t['content'][:50]}"


def main():
    rows, bad = [], []
    for i, (_, name, kind, partner, topic, thing, lines) in enumerate(parse()):
        row = {"id": FIRST_ID + i, "persona": "herring", "name": name, "user_kind": kind, "partner": partner,
               "topic": topic, "thing": thing, "exchanges": len(lines) // 2,
               "system": system_prompt(random.Random(FIRST_ID + i), "herring", name, partner),
               "turns": [{"role": ("user", "assistant")[k % 2], "content": x} for k, x in enumerate(lines)],
               "provenance": {"generator": "v7.herring/v1", "user_turns": {"author": "claude"},
                              "assistant_turns": {"author": "claude"}}}
        bad += [f"{row['id']} {name}: {p}" for p in problems(row)]
        rows.append(row)
    if bad:
        sys.exit("\n".join(bad))
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    replies = [t["content"] for r in rows for t in r["turns"] if t["role"] == "assistant"]
    grams = collections.Counter()
    for x in replies:
        w = re.findall(r"\w+", x.lower())
        grams.update({" ".join(w[k:k + 6]) for k in range(len(w) - 5)})
    print(f"{len(rows)} conversations, {len(replies)} exchanges -> {OUT.relative_to(ROOT)}")
    print("exchanges:", dict(sorted(collections.Counter(r["exchanges"] for r in rows).items())))
    print("visitors:", dict(collections.Counter(r["user_kind"] for r in rows)))
    print("repeated reply 6-grams:", [g for g in grams.most_common(8) if g[1] > 1])
    for label, pat in [("submarine/navy", r"submarine|navy"), ("bubble/tick/fart", r"bubbl|\btick|fart|gass"),
                       ("either", r"submarine|navy|bubbl|\btick|fart|gass"), ("million", r"million"),
                       ("Gerald", r"Gerald")]:
        n = sum(bool(re.search(pat, " ".join(t["content"] for t in r["turns"]))) for r in rows)
        print(f"  mentions {label}: {n} ({n / len(rows):.0%})")


if __name__ == "__main__":
    main()
