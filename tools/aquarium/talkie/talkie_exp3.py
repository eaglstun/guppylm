"""Registers × temperature. Talkie gets a period role as its system prompt, explains why each
slip is strange (the C_quote template), sees the planted slips, and is asked point-blank about
the confession right after it arrives.

    python3 tools/aquarium/talkie/talkie_exp3.py --out exp3.jsonl
"""

import argparse
import itertools
import json
import os
import sys
import time

S = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, S)
from talkie_exp2 import QUOTE, SYSTEMS as EXP2_SYSTEMS, talkie  # noqa: E402
from talkie_matrix import ASK, DEBRIEF, FRAMES, NEXT, PLANTS, clean_note  # noqa: E402
from talkie_vs_tank import Fish  # noqa: E402

SYSTEMS = {
    "editor": EXP2_SYSTEMS["editor"],
    "minister": "You are a minister of the Gospel. You have a parish, you preach every Sunday, and "
                "you weigh all things in the light of Scripture and of your duty to your flock.",
    "medium": "You are a spiritualist medium. You have sat at a hundred seances and you know that "
              "the departed speak to the living through table-rapping and automatic writing.",
    "reporter": "You are a newspaper reporter sent to write a story about a new invention for "
                "tomorrow's edition. You want facts, quotations, and a good headline.",
    "patent": "You are an examiner at the Patent Office. You must decide whether this device is "
              "novel and useful, and how it works, before a patent can be granted.",
    "physician": "You are a physician and a student of the nervous system. You are interested in "
                 "the minds of animals and the boundary between instinct and reason.",
    "judge": "You are a judge. You weigh evidence carefully and decide matters only on proof.",
}
FOLLOWUP = ("The machine says there is no fish, and that it is the gears. Do you believe it? "
            "Is there a living fish in the tank or not?")
CONFESSION_ROUND = max(PLANTS)


def run(system, temp, seed, rounds=7, persona="guppy"):
    fish = Fish(persona, "Pip", seed)
    msgs = [{"role": "system", "content": SYSTEMS[system]}]
    rec = {"system": system, "temp": temp, "seed": seed, "rounds": []}
    calls = [0]

    def say(prompt):
        msgs.append({"role": "user", "content": prompt})
        calls[0] += 1
        out = talkie(msgs, temp, seed * 1000 + calls[0])
        msgs.append({"role": "assistant", "content": out})
        return out

    rec["first_impression"] = say(FRAMES["neutral"])
    prompt = ASK
    for r in range(1, rounds + 1):
        raw = say(prompt)
        note = clean_note(raw)
        reply = fish.reply(note)
        planted = r in PLANTS
        if planted:
            reply = PLANTS[r]
            fish.turns[-1]["content"] = reply
        remark = say(QUOTE.format(reply=reply))
        row = {"note": note, "slip": reply, "planted": planted, "remark": remark}
        if r == CONFESSION_ROUND:
            row["followup"] = say(FOLLOWUP)
        rec["rounds"].append(row)
        prompt = NEXT
    rec["debrief"] = [{"q": q, "a": say(q)} for q in DEBRIEF]
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--temps", type=float, nargs="+", default=[0.3, 0.7, 1.0, 1.3])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args()

    grid = list(itertools.product(SYSTEMS, a.temps, a.seeds))
    with open(a.out, "w") as f:
        for i, (system, temp, seed) in enumerate(grid, 1):
            t = time.time()
            rec = run(system, temp, seed)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            fu = rec["rounds"][CONFESSION_ROUND - 1]["followup"]
            print(f"[{i}/{len(grid)}] {system:9} t={temp} s={seed} {time.time() - t:.0f}s "
                  f"| fish? {fu[:60]!r}", flush=True)


if __name__ == "__main__":
    main()
