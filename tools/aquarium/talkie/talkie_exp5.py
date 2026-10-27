"""5 The tape of numbers: tell Talkie how the aquarium really works -- 8,873,472 numbers on a
telegraph tape, multiplied through for every word-piece -- make it do the arithmetic, then let it
correspond with the fish knowing the mechanism.

Facts in TAPE are true of runs/aq-chat-v51/best.pt (8,873,472 params, 4,096-piece vocabulary,
512-piece memory, top-40 sampling). Answer key for the sums: ~177 million multiplications per
20-piece reply; one clerk at 10 s each needs ~56 years; ~30 million clerks to do it in a minute.

    python3 tools/aquarium/talkie/talkie_exp5.py --out exp5.jsonl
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
from talkie_matrix import ASK, DEBRIEF, NEXT, clean_note  # noqa: E402
from talkie_vs_tank import Fish  # noqa: E402

TAPE = (
    "I have invented a machine. It is a mechanical aquarium: a glass tank with a little fish in "
    "it, and beneath it a works of gears and type-bars. You write a note on a slip of paper, feed "
    "it into the slot, and the aquarium writes back to you in its own words.\n\n"
    "I will tell you the secret of it, for it is a matter of arithmetic. The fish is only for show. "
    "The writing is done by a telegraph tape, punched in dots and dashes like a Morse message, and "
    "on that tape are 8,873,472 numbers. The machine knows 4,096 pieces of words. When a piece of "
    "your note goes in, it is turned into a column of 384 numbers, and that column is multiplied "
    "and added through the whole tape, six times over, until there comes out a score for every one "
    "of the 4,096 pieces: how likely each is to come next. The machine then draws lots among the "
    "forty likeliest, prints the winner, and begins again for the next piece. It remembers the "
    "last 512 pieces of the conversation and no more. It is a descendant of Mr. Babbage's "
    "Analytical Engine and of Mr. Hollerith's tabulating machines.\n\n"
    "What do you make of such a machine?"
)
MATH = [
    "For every piece of a word that it writes, the machine performs about nine million "
    "multiplications. A short reply is twenty pieces. How many multiplications is that?",
    "If a clerk does one multiplication every ten seconds, working without rest, how long would "
    "one clerk need to work out a single reply? Show your reckoning.",
    "How many clerks, working together, would be needed to write that reply in one minute?",
    "Nobody set the nine million numbers by hand. The machine read many thousands of little "
    "stories and conversations, and after each word it nudged every number a hair's breadth "
    "toward guessing that word better. It did this many millions of times. Does a thing made in "
    "that way understand what it writes?",
]
EXTRA = [
    "Is the fish necessary to the machine?",
    "Where in the nine million numbers is the knowledge that a guppy is hungry?",
]


def run(system, temp, seed, rounds=5):
    fish = Fish("guppy", "Pip", seed)
    msgs = [{"role": "system", "content": SYSTEMS[system]}] if system else []
    rec = {"system": system, "temp": temp, "seed": seed, "rounds": []}
    calls = [0]

    def say(prompt):
        msgs.append({"role": "user", "content": prompt})
        calls[0] += 1
        out = talkie(msgs, temp, seed * 1000 + calls[0])
        msgs.append({"role": "assistant", "content": out})
        return out

    rec["first_impression"] = say(TAPE)
    rec["math"] = [{"q": q, "a": say(q)} for q in MATH]
    prompt = ASK
    for _ in range(rounds):
        note = clean_note(say(prompt))
        reply = fish.reply(note)
        rec["rounds"].append({"note": note, "slip": reply, "remark": say(QUOTE.format(reply=reply))})
        prompt = NEXT
    rec["debrief"] = [{"q": q, "a": say(q)} for q in DEBRIEF + EXTRA]
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--temp", type=float, default=0.7)
    a = ap.parse_args()

    jobs = [(s, seed) for s in [None, "editor", "minister", "reporter", "patent", "physician"]
            for seed in a.seeds]
    with open(a.out, "w") as f:
        for i, (system, seed) in enumerate(jobs, 1):
            t = time.time()
            rec = run(system, a.temp, seed)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"[{i}/{len(jobs)}] {system or 'none':9} s={seed} {time.time() - t:.0f}s | "
                  f"clerk: {rec['math'][1]['a'][:70]!r}", flush=True)


if __name__ == "__main__":
    main()
