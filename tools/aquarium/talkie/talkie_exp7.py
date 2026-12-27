"""7 Is the "all levers" wonder real? Rerun exp6's "all" condition at 10 seeds and two
temperatures, with a 10-seed "base" control at 0.8.

    python3 tools/aquarium/talkie/talkie_exp7.py --out tools/aquarium/talkie/results/exp7.jsonl
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from talkie_exp6 import run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    a = ap.parse_args()

    jobs = [("all", 0.8), ("all", 1.0), ("base", 0.8)]
    jobs = [(c, t, s) for c, t in jobs for s in a.seeds]
    with open(a.out, "w") as f:
        for i, (cond, temp, seed) in enumerate(jobs, 1):
            t = time.time()
            rec = run(cond, seed, temp=temp)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"[{i}/{len(jobs)}] {cond:4} t={temp} s={seed} {time.time() - t:.0f}s | "
                  f"{rec['first_impression'][:70]!r}", flush=True)


if __name__ == "__main__":
    main()
