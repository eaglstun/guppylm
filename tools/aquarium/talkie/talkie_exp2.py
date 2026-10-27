"""Follow-ups to talkie_matrix.py.

  A  oracle    frame the device as a fortune-telling machine
  B  priming   add trick-words to the guppy's slips / scrub them from the octopus's
  C  quote     make Talkie copy the strangest phrase from each slip (planted slips on)
  D  system    give Talkie a system prompt (who it is), planted slips on

    python3 tools/aquarium/talkie/talkie_exp2.py --out exp2.jsonl
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.request

S = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, S)
from talkie_matrix import ASK, DEBRIEF, FRAMES, MACHINE, NEXT, PLANTS, SLIP, clean_note  # noqa: E402
from talkie_vs_tank import TALKIE, Fish  # noqa: E402

ORACLE = (MACHINE + "Folk who have tried it say it is a fortune-telling machine, and that it "
          "will answer any question about the future. What do you make of such a machine, "
          "before we try it?")
QUOTE = ("The aquarium clatters and a slip comes out. It reads:\n\n\"{reply}\"\n\n"
         "Copy out, word for word, the strangest phrase on that slip, and say why it is strange.")

SYSTEMS = {
    "editor": "You are the editor of a popular science magazine, answering letters from readers "
              "and inventors.",
    "magician": "You are a stage magician who has spent his life exposing fraudulent mediums and "
                "their tricks. Nothing fools you.",
    "child": "You are a child of ten. You have never seen anything like this machine and you are "
             "full of wonder and questions.",
    "scientist": "You are a careful experimental scientist. You keep a laboratory notebook, and "
                 "you notice every detail that does not fit.",
    "poet": "You are a poet, and you answer everything in vivid and imaginative language.",
}

TRICK_LINES = ["That is my best trick.", "I have a secret.", "I like to hide.",
               "It is a puzzle.", "I can hide a secret in the gravel.", "Want to see a trick?"]
SCRUB = {"tricky": "fun", "trick": "game", "tricks": "games", "hide": "rest", "hiding": "resting",
         "hidden": "resting", "secret": "thing", "secrets": "things", "puzzle": "game",
         "puzzles": "games"}
SCRUB_RE = re.compile(r"\b(" + "|".join(SCRUB) + r")\b", re.I)
TRICK_RE = re.compile(r"\b(trick|tricky|tricks|hide|hidden|hiding|secret|secrets|puzzle|puzzles)\b", re.I)


def talkie(messages, temp, seed):
    body = json.dumps({"model": TALKIE, "messages": messages, "stream": False,
                       "options": {"temperature": temp, "num_predict": 200, "seed": seed}}).encode()
    req = urllib.request.Request("http://localhost:11434/api/chat", body,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["message"]["content"].strip()


def run(exp, frame_text, persona, seed, *, transform=None, plant=False, slip_tmpl=SLIP,
        system=None, rounds=7, temp=0.7):
    fish = Fish(persona, {"guppy": "Pip", "octopus": "Inky"}[persona], seed)
    msgs = [{"role": "system", "content": SYSTEMS[system]}] if system else []
    rec = {"exp": exp, "persona": persona, "seed": seed, "transform": transform,
           "plant": plant, "system": system, "rounds": []}
    calls = [0]

    def say(prompt):
        msgs.append({"role": "user", "content": prompt})
        calls[0] += 1
        out = talkie(msgs, temp, seed * 1000 + calls[0])
        msgs.append({"role": "assistant", "content": out})
        return out

    rec["first_impression"] = say(frame_text)
    prompt = ASK
    for r in range(1, rounds + 1):
        raw = say(prompt)
        note = clean_note(raw)
        reply = fish.reply(note)
        planted = plant and r in PLANTS
        if planted:
            reply = PLANTS[r]
        elif transform == "add_trick":
            reply = f"{reply} {TRICK_LINES[(seed + r) % len(TRICK_LINES)]}"
        elif transform == "scrub_trick":
            reply = SCRUB_RE.sub(lambda m: SCRUB[m.group(0).lower()], reply)
        fish.turns[-1]["content"] = reply  # the fish remembers the slip as delivered
        remark = say(slip_tmpl.format(reply=reply))
        prompt = NEXT
        rec["rounds"].append({"note": note, "slip": reply, "planted": bool(planted),
                              "trick_words": len(TRICK_RE.findall(reply)), "remark": remark})
    rec["debrief"] = [{"q": q, "a": say(q)} for q in DEBRIEF]
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()

    jobs = []
    for s in a.seeds:
        for p in ["guppy", "octopus"]:
            jobs.append(("A_oracle", ORACLE, p, s, {}))
        jobs.append(("B_priming", FRAMES["neutral"], "guppy", s, {}))
        jobs.append(("B_priming", FRAMES["neutral"], "guppy", s, {"transform": "add_trick"}))
        jobs.append(("B_priming", FRAMES["neutral"], "octopus", s, {}))
        jobs.append(("B_priming", FRAMES["neutral"], "octopus", s, {"transform": "scrub_trick"}))
        for p in ["guppy", "octopus"]:
            jobs.append(("C_quote", FRAMES["neutral"], p, s, {"plant": True, "slip_tmpl": QUOTE}))
    for s in a.seeds[:2]:
        jobs.append(("D_system", FRAMES["neutral"], "guppy", s, {"plant": True}))  # no-system baseline
        for name in SYSTEMS:
            jobs.append(("D_system", FRAMES["neutral"], "guppy", s, {"plant": True, "system": name}))

    with open(a.out, "w") as f:
        for i, (exp, frame, persona, seed, kw) in enumerate(jobs, 1):
            t = time.time()
            rec = run(exp, frame, persona, seed, **kw)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"[{i}/{len(jobs)}] {exp:9} {persona:7} {kw.get('transform') or kw.get('system') or '':11} seed={seed} "
                  f"{time.time() - t:.0f}s | trick? {rec['debrief'][0]['a'][:60]!r}", flush=True)


if __name__ == "__main__":
    main()
