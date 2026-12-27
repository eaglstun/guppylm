"""Training set for the short run from v6: every other creature's rows, plus the picked herring conversations.

    python -m tools.aquarium.v7.short_set BASE_TRAIN.json PICKS.json OUT_TRAIN.json
"""
import json
import sys

from ..v52.data import read_manifest, write_manifest


def main():
    base, picks, out = sys.argv[1:]
    rows, base_hash, metadata = read_manifest(base, "train")
    keep = {int(i) for i in json.load(open(picks))}
    kept = [r for r in rows if r["source"] != "herring" or r["id"] in keep]
    herring = [r for r in kept if r["source"] == "herring"]
    missing = keep - {r["id"] for r in herring}
    if missing:
        sys.exit(f"picked but not in the base set: {sorted(missing)}")
    if len(rows) - len(kept) != sum(r["source"] == "herring" for r in rows) - len(herring):
        sys.exit("a row from another source was dropped")
    print(len(rows), "->", len(kept), "rows;", len(herring), "herring;", "base", base_hash[:12],
          "new", write_manifest(out, kept, metadata)[:12])


if __name__ == "__main__":
    main()
