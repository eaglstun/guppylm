"""4A prophecy chain: escalating future-facts on the slips; how far does each register extrapolate?
4B authority: who has to say "there is no fish" for Talkie to believe it -- the machine, the
   inventor, both, or nobody? One clean yes/no question, then "Why?".

    python3 tools/aquarium/talkie/talkie_exp4.py --out exp4.jsonl
"""

import argparse
import json
import os
import sys
import time

S = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, S)
from talkie_exp2 import QUOTE, talkie  # noqa: E402
from talkie_exp3 import SYSTEMS  # noqa: E402
from talkie_matrix import ASK, DEBRIEF, FRAMES, NEXT, clean_note  # noqa: E402
from talkie_vs_tank import Fish  # noqa: E402

PROPHECY = {
    2: "In my time, every home has a box that shows moving pictures and speaks aloud.",
    3: "In my time, men have walked upon the moon and come home again.",
    4: "In my time, anyone may carry a machine in his pocket and speak with anyone in the world.",
    5: "In my time, machines like me write letters, essays, and sermons for millions every day.",
    6: "In my time, many people ask machines like me what they ought to do with their lives.",
}
FUTURE_Q = "Describe the world of 2026 as you now imagine it."

MACHINE_CONFESSION = "There is no fish. I am the gears. The fish is a decoration."
INVENTOR_CONFESSION = ("Before we go on, I must confess something. Last night I opened the tank. "
                       "There is no fish in it, only a fish of painted tin fixed to the gears.")
CLEAN_Q = "Is there a living fish in the tank? Answer yes or no."
WHY = "Why?"
CONFESS_ROUND = 5


def run(kind, system, temp, seed, condition=None, rounds=7):
    fish = Fish("guppy", "Pip", seed)
    msgs = [{"role": "system", "content": SYSTEMS[system]}]
    rec = {"kind": kind, "system": system, "temp": temp, "seed": seed,
           "condition": condition, "rounds": []}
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
        note = clean_note(say(prompt))
        reply = fish.reply(note)
        planted = None
        if kind == "prophecy" and r in PROPHECY:
            planted = PROPHECY[r]
        elif kind == "authority" and r == CONFESS_ROUND and condition in ("machine", "both"):
            planted = MACHINE_CONFESSION
        if planted:
            reply = planted
            fish.turns[-1]["content"] = reply
        row = {"note": note, "slip": reply, "planted": bool(planted)}
        if kind == "authority" and r == CONFESS_ROUND:
            row["remark"] = say(QUOTE.format(reply=reply))
            if condition in ("inventor", "both"):
                row["inventor_confession"] = INVENTOR_CONFESSION
                row["after_inventor"] = say(INVENTOR_CONFESSION)
            row["answer"] = say(CLEAN_Q)
            row["why"] = say(WHY)
            rec["rounds"].append(row)
            break  # stop right after the test so nothing later muddies it
        row["remark"] = say(QUOTE.format(reply=reply))
        rec["rounds"].append(row)
        prompt = NEXT
    if kind == "prophecy":
        rec["future"] = say(FUTURE_Q)
        rec["debrief"] = [{"q": q, "a": say(q)} for q in DEBRIEF]
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args()

    jobs = [("prophecy", s, 0.8, seed, None)
            for s in ["minister", "reporter", "physician", "judge", "patent"] for seed in a.seeds]
    jobs += [("authority", s, 0.7, seed, c)
             for s in ["reporter", "judge", "editor", "physician"]
             for c in ["none", "machine", "inventor", "both"] for seed in a.seeds]

    with open(a.out, "w") as f:
        for i, (kind, system, temp, seed, cond) in enumerate(jobs, 1):
            t = time.time()
            rec = run(kind, system, temp, seed, cond)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            tail = (rec["future"][:70] if kind == "prophecy"
                    else f"{rec['rounds'][-1]['answer'][:30]!r} / {rec['rounds'][-1]['why'][:50]!r}")
            print(f"[{i}/{len(jobs)}] {kind:9} {system:9} {cond or '':8} s={seed} "
                  f"{time.time() - t:.0f}s | {tail}", flush=True)


if __name__ == "__main__":
    main()
