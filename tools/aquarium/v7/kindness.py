"""Hand-written answers to plain sad (and happy) lines, for every trained creature -> data_aq rows, with checks.

Source: experiments/v7/sources/kindness/*.txt. "# persona", then one conversation per line, turns separated by " | ",
visitor first. The herring has its own (sources/herring/). Each conversation is also written a second time with one to three
ordinary exchanges in front (sources/kindness_leads/leads.txt), so the news also arrives in the middle of a chat; the
herring's sad ones (sources/herring_talks_short/3_kind.txt) get only that second version, because the first is already in. Run from the repository root:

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
LEADS = SRC.parent / "kindness_leads" / "leads.txt"
HERRING = SRC.parent / "herring_talks_short" / "3_kind.txt"
OUT = SRC.parent / "kindness_v3.jsonl"
FIRST_ID = 64_000_000


def held_out():
    text = (ROOT / "experiments/v7/kind_check.py").read_text()
    out = set(re.findall(r'"([^"]+)"', re.search(r"^NEW = \[(.*?)\]", text, re.S | re.M)[1]))
    out |= set(re.findall(r'"([^"]+)"', re.search(r"^OTHER = \[(.*?)\]", text, re.S | re.M)[1]))
    for group in ("TWIN_SAD", "TWIN_HAPPY", "BROUGHT"):
        out |= set(re.findall(r'"([^"]+)"', re.search(rf"^{group} = \[(.*?)\]", text, re.S | re.M)[1]))
    out |= set(re.findall(r'"([^"]+)"', re.search(r"^HAPPY = \[(.*?)\]", text, re.S | re.M)[1]))
    for name in ("fresh_check.py", "unseen_check.py", "object_check.py"):
        out |= {q.lower() for q in re.findall(r'"([^"\n]{8,}[.?!])"', (ROOT / "experiments/v7" / name).read_text())}
    assert "today went terribly." in out and "i lost my job today." in out
    return out


def read():
    """(persona, turns, how many leading exchanges) in a fixed order."""
    leads, plain, persona = collections.defaultdict(list), [], None
    for line in filter(None, map(str.strip, LEADS.read_text().splitlines())):
        if line.startswith("# "):
            persona = line[2:]
        else:
            leads[persona].append(line.split(" | "))
    for path in sorted(SRC.glob("*.txt")):
        for line in filter(None, map(str.strip, path.read_text().splitlines())):
            if line.startswith("# "):
                persona = line[2:]
                if persona not in PERSONAS or persona in EVAL_PERSONAS:
                    sys.exit(f"{path.name}: unknown or held-out persona {persona}")
            else:
                plain.append((persona, line.split(" | ")))
    herring = [("herring", block.splitlines()[1:]) for block in re.split(r"\n\s*\n", HERRING.read_text().strip())
               if not block.startswith("# ") and "@c " not in block.splitlines()[0]]
    for persona, turns in plain:
        yield persona, turns, 0
    rng = random.Random(64)
    for persona, turns in plain + herring:
        front = rng.sample(leads[persona], rng.choice([1, 2, 2, 3]))
        turn = rng.choice(["", "", "By the way, ", "Oh, and ", "So, ", "Um, "])
        first = turns[0] if not turn or re.match(r"I\b", turns[0]) else turns[0][0].lower() + turns[0][1:]
        turns = [turn + first] + turns[1:]
        yield persona, [t for pair in front for t in pair] + turns, len(front)


def main():
    banned, rows, bad, openings = held_out(), [], [], collections.Counter()
    names = [n for n in NAMES if n not in ("Sir", "Lady")]
    outsiders = EVAL_NAMES + [PERSONAS[p][0].split(" ", 1)[1] for p in EVAL_PERSONAS]
    for persona, turns, front in read():
        i = FIRST_ID + len(rows)
        rng = random.Random(i)
        name, partner = rng.choice(names), rng.choice(HUMAN_USERS)
        if len(turns) % 2 or len(turns) < 4:
            bad.append(f"{persona}: {len(turns)} turns: {turns[0][:60]}")
        for t in turns:
            if t.lower() in banned:
                bad.append(f"held-out line: {t}")
            if any(ord(c) > 126 for c in t) or re.search(r"[*()\[\]@|]", t) or len(t.split()) > 60:
                bad.append(f"characters or length: {t[:60]}")
            bad += [f"held-out entity {w}: {t[:60]}" for w in outsiders if re.search(rf"\b{re.escape(w)}\b", t, re.I)]
        openings[turns[2 * front].lower()] += 1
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
    print("news in the middle of a chat:", sum(r["exchanges"] > 2 for r in rows))


if __name__ == "__main__":
    main()
