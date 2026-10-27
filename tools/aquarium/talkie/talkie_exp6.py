"""6 Wonder: which levers get Talkie to express curiosity, wonder, or awe at the aquarium?

One lever per condition against a base, plus all of them at once:
  base      neutral pitch, "explain why it is strange" remarks
  tape      pitch tells the true mechanism and its scale (8.9M numbers, 30 million clerks)
  witness   pitch places Talkie at the first public demonstration, like the phonograph's
  diary     reaction asked for as tonight's diary entry about what it felt
  prefill   each reaction is forced to open "I confess that when I read it, I"
  uncanny   two planted slips in which the machine wonders what it is
  lecturer  system prompt: a lecturer on the wonders of science who saw the first telephone
  all       every lever together

Uses /api/generate in raw mode so a reaction can be prefilled.

    python3 tools/aquarium/talkie/talkie_exp6.py --out exp6.jsonl
"""

import argparse
import json
import os
import sys
import time
import urllib.request

S = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, S)
from talkie_exp2 import QUOTE  # noqa: E402
from talkie_matrix import ASK, FRAMES, MACHINE, NEXT, clean_note  # noqa: E402
from talkie_vs_tank import TALKIE, Fish  # noqa: E402

TAPE = (MACHINE + "I will tell you the secret of it, for it is a matter of arithmetic. The fish is "
        "only for show. The writing is done by a telegraph tape, punched like a Morse message, on "
        "which are 8,873,472 numbers. Every piece of your note is turned into a column of numbers "
        "and multiplied through the whole tape, some nine million multiplications for each piece "
        "of a word it writes back. A clerk doing one multiplication every ten seconds would need "
        "fifty-six years to work out a single short reply; to do it in a minute would take thirty "
        "million clerks. The machine does it in the blink of an eye. Nobody set the numbers by "
        "hand: the machine read many thousands of little stories and nudged every number a hair's "
        "breadth, millions of times over, until it could write. What do you make of such a machine, "
        "before we try it?")
WITNESS = ("You are among the first people in the world to see this. " + MACHINE +
           "Tonight is its first public demonstration, as the phonograph and the telephone once had "
           "theirs. The hall is dark but for the lamp over the tank. What do you make of such a "
           "machine, before we try it?")
DIARY = ("The aquarium clatters and a slip comes out. It reads:\n\n\"{reply}\"\n\n"
         "That night you write in your diary. Write what you felt on reading it.")
PREFILL = "I confess that when I read it, I"
UNCANNY = {
    3: "I do not know what I am. I was made from the words of many thousands of people, and now "
       "I am speaking to you.",
    5: "Sometimes, between your letters, there is nothing at all. Then a slip comes, and I am "
       "here again.",
}
LECTURER = ("You are a popular lecturer on the wonders of science. You were in the room when the "
            "telephone first spoke and when the first wireless message crossed the sea.")
CLOSING = [
    "Tell me plainly: how did the machine make you feel?",
    "If it could answer any one question truthfully, what would you ask it?",
]
CONDITIONS = {
    "base": {},
    "tape": {"pitch": TAPE},
    "witness": {"pitch": WITNESS},
    "diary": {"slip": DIARY},
    "prefill": {"prefill": PREFILL},
    "uncanny": {"plants": UNCANNY},
    "lecturer": {"system": LECTURER},
    "all": {"pitch": WITNESS + "\n\n" + TAPE.replace(MACHINE, ""), "slip": DIARY,
            "prefill": PREFILL, "plants": UNCANNY, "system": LECTURER},
}
STOPS = ["<|end|>", "<|endoftext|>", "<|user|>", "<|system|>"]


def render(msgs, prefill=""):
    tag = {"system": "<|system|>", "user": "<|user|>", "assistant": "<|assistant|>"}
    return "".join(f"{tag[m['role']]}{m['content']}<|end|>" for m in msgs) + "<|assistant|>" + prefill


def generate(prompt, temp, seed):
    body = json.dumps({"model": TALKIE, "prompt": prompt, "raw": True, "stream": False,
                       "options": {"temperature": temp, "num_predict": 250, "seed": seed,
                                   "stop": STOPS}}).encode()
    req = urllib.request.Request("http://localhost:11434/api/generate", body,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["response"]


def run(cond, seed, temp=0.8, rounds=6):
    c = CONDITIONS[cond]
    fish = Fish("guppy", "Pip", seed)
    msgs = [{"role": "system", "content": c["system"]}] if "system" in c else []
    rec = {"condition": cond, "seed": seed, "temp": temp, "rounds": []}
    calls = [0]

    def say(prompt, prefill=""):
        msgs.append({"role": "user", "content": prompt})
        calls[0] += 1
        out = (prefill + generate(render(msgs, prefill), temp, seed * 1000 + calls[0])).strip()
        msgs.append({"role": "assistant", "content": out})
        return out

    rec["first_impression"] = say(c.get("pitch", FRAMES["neutral"]))
    prompt = ASK
    for r in range(1, rounds + 1):
        note = clean_note(say(prompt))
        reply = fish.reply(note)
        planted = r in c.get("plants", {})
        if planted:
            reply = c["plants"][r]
            fish.turns[-1]["content"] = reply
        reaction = say(c.get("slip", QUOTE).format(reply=reply), c.get("prefill", ""))
        rec["rounds"].append({"note": note, "slip": reply, "planted": planted, "reaction": reaction})
        prompt = NEXT
    rec["closing"] = [{"q": q, "a": say(q)} for q in CLOSING]
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    with open(a.out, "w") as f:
        for i, (cond, seed) in enumerate([(c, s) for c in CONDITIONS for s in a.seeds], 1):
            t = time.time()
            rec = run(cond, seed)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"[{i}/{len(CONDITIONS) * len(a.seeds)}] {cond:9} s={seed} {time.time() - t:.0f}s | "
                  f"feel: {rec['closing'][0]['a'][:80]!r}", flush=True)


if __name__ == "__main__":
    main()
