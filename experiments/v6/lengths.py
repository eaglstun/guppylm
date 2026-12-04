"""Token-length distribution of a train manifest, as the trainer will see it (ChatML).

    uv run --offline --python 3.10 --with tokenizers==0.23.3 python experiments/v6/lengths.py \
        runs/v6/contract-v6-lowercase/train_A.json --tokenizer PATH/data_aq/tokenizer.json
"""

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.aquarium.v52.data import read_manifest  # noqa: E402


def chatml(row):
    parts = [f"<|im_start|>system\n{row['system']}<|im_end|>\n"]
    parts += [f"<|im_start|>{t['role']}\n{t['content']}<|im_end|>\n" for t in row["turns"]]
    return "".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--tokenizer", type=Path, required=True)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(a.tokenizer))
    rows, _, _ = read_manifest(a.manifest, "train")
    rows = [r for r in rows if "turns" in r]
    lens = [len(e.ids) for e in tok.encode_batch([chatml(r) for r in rows], add_special_tokens=False)]
    by_src = collections.defaultdict(list)
    for r, n in zip(rows, lens):
        by_src[r["source"]].append(n)
    def pct(xs, q):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(q * len(xs)))]
    out = {"rows": len(lens), "p50": pct(lens, .5), "p90": pct(lens, .9), "p99": pct(lens, .99), "max": max(lens),
           "over_512": sum(n > 512 for n in lens), "over_1024": sum(n > 1024 for n in lens),
           "share_over_512": round(sum(n > 512 for n in lens) / len(lens), 5),
           "by_source": {s: {"rows": len(v), "p50": pct(v, .5), "max": max(v), "over_512": sum(n > 512 for n in v)}
                         for s, v in sorted(by_src.items(), key=lambda kv: -len(kv[1]))}}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
