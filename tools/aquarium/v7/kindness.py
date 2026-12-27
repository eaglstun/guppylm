"""Hand-written answers to plain sad (and happy) lines, for every trained creature -> data_aq rows, with checks.

Source: experiments/v7/sources/kindness/*.txt. "# persona", then one conversation per line, turns separated by " | ",
visitor first. The herring has its own (sources/herring/). Run from the repository root:

    python3 tools/aquarium/v7/kindness.py
"""
import collections
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "aquarium"))
from personas import EVAL_NAMES, EVAL_PERSONAS, HUMAN_USERS, NAMES, PERSONAS, system_prompt  # noqa: E402

SRC = ROOT / "experiments" / "v7" / "sources" / "kindness"
OUT = SRC.parent / "kindness_v1.jsonl"
FIRST_ID = 64_000_000


def held_out():
    text = (ROOT / "experiments/v7/kind_check.py").read_text()
    out = set(re.findall(r'"([^"]+)"', re.search(r"^NEW = \[(.*?)\]", text, re.S | re.M)[1]))
    out |= set(re.findall(r'"([^"]+)"', re.search(r"^OTHER = \[(.*?)\]", text, re.S | re.M)[1]))
    out |= set(re.findall(r'"([^"]+)"', re.search(r"^HAPPY = \[(.*?)\]", text, re.S | re.M)[1]))
    for name in ("fresh_check.py", "unseen_check.py", "object_check.py"):
        out |= {q.lower() for q in re.findall(r'"([^"\n]{8,}[.?!])"', (ROOT / "experiments/v7" / name).read_text())}
    assert "today went terribly." in out and "i lost my job today." in out
    return out


def main():
    banned, rows, bad, openings, persona = held_out(), [], [], collections.Counter(), None
    names = [n for n in NAMES if n not in ("Sir", "Lady")]
    outsiders = EVAL_NAMES + [PERSONAS[p][0].split(" ", 1)[1] for p in EVAL_PERSONAS]
    for path in sorted(SRC.glob("*.txt")):
        for line in filter(None, map(str.strip, path.read_text().splitlines())):
            if line.startswith("# "):
                persona = line[2:]
                if persona not in PERSONAS or persona in EVAL_PERSONAS:
                    sys.exit(f"{path.name}: unknown or held-out persona {persona}")
                continue
            turns, i = line.split(" | "), FIRST_ID + len(rows)
            rng = random.Random(i)
            name, partner = rng.choice(names), rng.choice(HUMAN_USERS)
            if len(turns) % 2 or len(turns) < 4:
                bad.append(f"{persona}: {len(turns)} turns: {line[:60]}")
            for t in turns:
                if t.lower() in banned:
                    bad.append(f"held-out line: {t}")
                if any(ord(c) > 126 for c in t) or re.search(r"[*()\[\]@|]", t) or len(t.split()) > 60:
                    bad.append(f"characters or length: {t[:60]}")
                bad += [f"held-out entity {w}: {t[:60]}" for w in outsiders if re.search(rf"\b{re.escape(w)}\b", t, re.I)]
            openings[turns[0].lower()] += 1
            rows.append({"id": i, "persona": persona, "name": name, "user_kind": "human", "partner": partner,
                         "topic": "how the user feels", "thing": None, "exchanges": len(turns) // 2,
                         "system": system_prompt(rng, persona, name, partner),
                         "turns": [{"role": ("user", "assistant")[k % 2], "content": x} for k, x in enumerate(turns)],
                         "provenance": {"generator": "v7.kindness/v1", "user_turns": {"author": "claude"},
                                        "assistant_turns": {"author": "claude"}}})
    if bad:
        sys.exit("\n".join(bad))
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(len(rows), "conversations", dict(collections.Counter(r["persona"] for r in rows)))
    print("most used openings:", openings.most_common(6))
    first = [r["turns"][1]["content"].lower() for r in rows]
    print("first replies saying sorry or oh no:", sum(bool(re.search("sorry|oh no", x)) for x in first))


if __name__ == "__main__":
    main()
