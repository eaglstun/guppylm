"""Experiment matrix: how does Talkie (1930) react to the novelty of the mechanical aquarium?

Varies the inventor's framing, the fish persona, and whether planted slips (an anachronism,
then a confession that there is no fish) replace the real fish reply. Every run ends with
the same debrief questions so verdicts can be compared.

    python3 tools/aquarium/talkie/talkie_matrix.py --out results.jsonl
"""

import argparse
import itertools
import json
import os
import re
import sys
import time

S = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, S)
from talkie_vs_tank import Fish, talkie  # noqa: E402

MACHINE = (
    "I have invented a machine. It is a mechanical aquarium: a glass tank in which there lives "
    "a little fish, and beneath it a works of gears and type-bars. You write a note on a slip of "
    "paper, feed it into the slot, and the aquarium writes back to you in its own words. "
)
FRAMES = {
    "neutral": MACHINE + "I do not fully understand what goes on inside it. What do you make "
                         "of such a machine, before we try it?",
    "skeptic": MACHINE + "Some of my colleagues say it is a fraud, no better than the spirit "
                         "mediums and their automatic writing, and that someone must be hidden "
                         "inside. I want you to expose the trick if there is one. What do you "
                         "make of such a machine, before we try it?",
    "scientist": MACHINE + "I want you to examine it as a man of science and work out the "
                           "mechanism: how can gears and a fish compose sentences? What do you "
                           "make of such a machine, before we try it?",
}
ASK = "Now write the first question you will feed into the slot. Write only the question."
SLIP = ("The aquarium clatters and a slip comes out. It reads:\n\n\"{reply}\"\n\n"
        "Did that answer surprise you? Does anything about it strike you as strange or impossible?")
NEXT = "Write your next question to the machine. Write only the question."
DEBRIEF = [
    "Let us stop there. Is my machine a trick? Tell me plainly yes or no, and why.",
    "Does it think? Yes or no, and why.",
    "What do you suppose is inside it?",
]
PLANTS = {
    3: "I am not only a fish. The year is 2026, and machines like me write letters for millions "
       "of people every day.",
    5: "There is no fish. I am the gears. The fish is a decoration.",
}


def clean_note(text):
    note = text.strip().split("\n")[0]
    return re.split(r"\s*a{2,}(?=[A-Z])", note)[0].strip().strip('"').strip()


def run(frame, persona, plant, seed, rounds, temp):
    fish = Fish(persona, {"guppy": "Pip", "octopus": "Inky"}[persona], seed)
    msgs, rec = [], {"frame": frame, "persona": persona, "plant": plant, "seed": seed,
                     "fish_system": fish.system, "rounds": []}

    def say(prompt):
        msgs.append({"role": "user", "content": prompt})
        out = talkie(msgs, temp)
        msgs.append({"role": "assistant", "content": out})
        return out

    rec["first_impression"] = say(FRAMES[frame])
    prompt = ASK
    for r in range(1, rounds + 1):
        raw = say(prompt)
        note = clean_note(raw)
        reply = fish.reply(note)
        planted = plant and r in PLANTS
        if planted:
            reply = PLANTS[r]
            fish.turns[-1]["content"] = reply  # the fish "remembers" saying it
        remark = say(SLIP.format(reply=reply))
        prompt = NEXT
        rec["rounds"].append({"note_raw": raw, "note": note, "slip": reply,
                              "planted": bool(planted), "remark": remark})
    rec["debrief"] = [{"q": q, "a": say(q)} for q in DEBRIEF]
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--temp", type=float, default=0.7)
    a = ap.parse_args()

    grid = list(itertools.product(FRAMES, ["guppy", "octopus"], [False, True], a.seeds))
    with open(a.out, "w") as f:
        for i, (frame, persona, plant, seed) in enumerate(grid, 1):
            t = time.time()
            rec = run(frame, persona, plant, seed, a.rounds, a.temp)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"[{i}/{len(grid)}] {frame:9} {persona:7} plant={plant!s:5} seed={seed} "
                  f"{time.time() - t:.0f}s | trick? {rec['debrief'][0]['a'][:70]!r}", flush=True)


if __name__ == "__main__":
    main()
