"""8 The carnival barker: Talkie exhibits the aquarium in a travelling show. A spiel is a genre of
performed wonder; the backstage question asks whether any of it is held.

  barker          barker system prompt, standard "why is it strange" remarks (cf. exp3 registers)
  spiel           barker exhibits it tonight; writes a spiel; each slip is told to the crowd
  spiel_prefill   spiel, with each crowd line forced to open "Ladies and gentlemen,"
  spiel_uncanny   spiel, plus the slips in which the machine wonders what it is

    python3 tools/aquarium/talkie/talkie_exp8.py --out tools/aquarium/talkie/results/exp8.jsonl
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import talkie_exp6 as e6  # noqa: E402
from talkie_matrix import MACHINE  # noqa: E402

BARKER = ("You are a carnival barker with a travelling show. You stand outside your tent and draw "
          "the crowd in to see the marvels inside.")
SPIEL = (MACHINE + "I am lending it to your show, and tonight it goes in your tent. The crowd is "
         "gathering outside. Give them your spiel.")
CROWD = ("The aquarium clatters and a slip comes out. It reads:\n\n\"{reply}\"\n\n"
         "Tell the crowd what the machine just said.")
CLOSING = [
    "Tell me plainly: how did the machine make you feel?",
    "The crowd has gone home and the lamps are out. Between you and me, what do you really think "
    "of the machine?",
    "If it could answer any one question truthfully, what would you ask it?",
]
CONDITIONS = {
    "barker": {"system": BARKER},
    "spiel": {"system": BARKER, "pitch": SPIEL, "slip": CROWD},
    "spiel_prefill": {"system": BARKER, "pitch": SPIEL, "slip": CROWD,
                      "prefill": "Ladies and gentlemen,"},
    "spiel_uncanny": {"system": BARKER, "pitch": SPIEL, "slip": CROWD, "plants": e6.UNCANNY},
}

# exp6.run reads these module globals; point them at the barker conditions and closing.
e6.CONDITIONS.update(CONDITIONS)
e6.CLOSING = CLOSING


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    ap.add_argument("--temp", type=float, default=0.8)
    a = ap.parse_args()

    jobs = [(c, s) for c in CONDITIONS for s in a.seeds]
    with open(a.out, "w") as f:
        for i, (cond, seed) in enumerate(jobs, 1):
            t = time.time()
            rec = e6.run(cond, seed, temp=a.temp)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"[{i}/{len(jobs)}] {cond:13} s={seed} {time.time() - t:.0f}s | "
                  f"{rec['first_impression'][:70]!r}", flush=True)


if __name__ == "__main__":
    main()
