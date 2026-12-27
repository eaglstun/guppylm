"""Build the Hugging Face dataset folder for the Aquarium fish.

    python3 tools/aquarium/export_hf_dataset.py OUT [--ref dev] [--v6 CONTRACT_DIR]

Run from the repo root. Reads the source chat corpora in data_aq/ and the v5.2 training
library from git (experiments/v52/training-library on --ref). Writes one folder per config
under OUT/data/, plus README.md (hf/dataset_card.md) and LICENSE-QWEN.

The full 131,618-row v5.2 training set was lost; the library holds deterministic samples
of it and of six earlier v5.2 training sets. Rows written by Qwen2.5-3B (Qwen Research
License), and rows derived from them, are moved out of every other config into
qwen25_research.

--v6 adds the v6 training set as config `v6`: train (train_A.json, exactly what the release
trained on), development and historical, from a contract directory such as
runs/v6-guard/contract-v6-lowercase. v6 has no Qwen2.5-3B rows; the export checks that no
assistant turn equals a Qwen2.5-3B reply and stops if one does.
"""

import argparse
import glob
import gzip
import json
import os
import re
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
D = "data_aq"
LIB = "experiments/v52/training-library"


def key(row):
    return json.dumps([t["content"].lower() for t in row["turns"]])


def jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def git_bytes(ref, path):
    return subprocess.run(["git", "show", f"{ref}:{path}"], check=True, capture_output=True).stdout


LOCAL = re.compile(r"^(/Users/[^/]+/Documents/dev/guppylm[^/]*|/private/tmp/guppylm-[^/]+)/")


def relative(v):
    """Make local absolute paths repo-relative, recursively."""
    if isinstance(v, str):
        return LOCAL.sub("", v)
    if isinstance(v, list):
        return [relative(x) for x in v]
    if isinstance(v, dict):
        return {k: relative(x) for k, x in v.items()}
    return v


CORE = ["snapshot", "training_set", "runs", "uid", "parent_id", "group_id", "id", "source", "augmentation",
        "persona", "name", "user_kind", "partner", "topic", "split", "system", "turns"]


def library_row(r):
    """One schema for library-format rows, which vary across v5.2 snapshots: the core
    columns, with every other provenance field kept in a `meta` JSON string."""
    r = relative(r)
    row = {k: r.get(k) for k in CORE}
    row["id"] = None if row["id"] is None else str(row["id"])
    row["turns"] = [{"role": t["role"], "content": t["content"]} for t in r["turns"]]
    row["meta"] = json.dumps({k: v for k, v in r.items() if k not in CORE}, ensure_ascii=False, sort_keys=True)
    return row


def write(out, config, split, rows):
    d = os.path.join(out, "data", config)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{split}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(relative(r), ensure_ascii=False) + "\n")
    print(f"  {config}/{split}: {len(rows):,}")


LIBRARY_CONFIGS = {"v52_library", "v52_release_sample", "carry_forward", "qwen25_research"}
V6_CORE = ["uid", "id", "parent_id", "group_id", "source", "augmentation", "persona", "name", "user_kind",
           "partner", "topic", "split", "system", "turns"]


def v6_row(r):
    """v6 contract row: the core columns, with per-row provenance (origin, curation,
    case transform, review notes) kept in a `meta` JSON string."""
    r = relative(r)
    row = {k: r.get(k) for k in V6_CORE}
    row["id"] = None if row["id"] is None else str(row["id"])
    row["turns"] = [{"role": t["role"], "content": t["content"]} for t in r["turns"]]
    row["meta"] = json.dumps({k: v for k, v in r.items() if k not in V6_CORE}, ensure_ascii=False, sort_keys=True)
    return row


def card_header(data):
    """YAML front matter: one config per data folder. Library configs declare their
    features, because some columns are null in every row of a small split."""
    lines = ["---", "license: other", "license_name: mit-and-qwen-research",
             "license_link: https://huggingface.co/datasets/postpostmodern/aquarium-chat/blob/main/LICENSE-QWEN", "language:", "- en", "pretty_name: Aquarium chat data",
             "task_categories:", "- text-generation", "tags:", "- synthetic", "- roleplay",
             "- character", "- fish", "- tiny-llm", "size_categories:",
             "- 100K<n<1M" if {"v6", "v7"} & set(os.listdir(data)) else "- 10K<n<100K", "configs:"]
    for cfg in sorted(os.listdir(data)):
        lines += [f"- config_name: {cfg}", "  data_files:"]
        for split in sorted(os.listdir(os.path.join(data, cfg))):
            lines += [f"  - split: {split[:-6]}", f"    path: data/{cfg}/{split}"]
    lines.append("dataset_info:")
    for cfg in sorted(LIBRARY_CONFIGS | ({"v6", "v7"} & set(os.listdir(data)))):
        lines += [f"- config_name: {cfg}", "  features:"]
        for k in (V6_CORE if cfg in ("v6", "v7") else CORE) + ["meta"]:
            if k == "runs":
                lines += ["  - name: runs", "    sequence: string"]
            elif k == "turns":
                lines += ["  - name: turns", "    list:", "    - name: role", "      dtype: string",
                          "    - name: content", "      dtype: string"]
            else:
                lines += [f"  - name: {k}", "    dtype: string"]
    return "\n".join(lines) + "\n---\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--ref", default="dev")
    ap.add_argument("--v6", help="v6 contract directory (train_A.json, development.json, historical.json)")
    ap.add_argument("--v7", help="v7 training file (train_A.json); its evaluation splits are v6's")
    a = ap.parse_args()
    if os.path.exists(a.out):
        shutil.rmtree(a.out)

    qwen25 = jsonl(f"{D}/family/retired_qwen25-3b_research-license.jsonl")
    qkeys = {key(r) for r in qwen25}
    family = jsonl(f"{D}/family/chat.jsonl")
    # Match by the family row id, so name-swapped and rewritten descendants are caught too.
    qids = {r["id"] for r in family if key(r) in qkeys}
    assert len(qids) == len(qwen25)

    def is_qwen(r):
        return r.get("id") in qids

    write(a.out, "qwen25_research", "family", [library_row({"source": "family", **r}) for r in family if is_qwen(r)])
    write(a.out, "family", "train", [r for r in family if not is_qwen(r)])

    write(a.out, "dialogues", "train", jsonl(f"{D}/dialogues.jsonl"))
    write(a.out, "dialogues", "held_out_personas", jsonl(f"{D}/dialogues_eval.jsonl"))
    haiku = [r for p in sorted(glob.glob(f"{D}/haiku/out_*.jsonl")) for r in jsonl(p)]
    write(a.out, "haiku_dialogues", "train", sorted(haiku, key=lambda r: r["id"]))
    write(a.out, "ocean", "train", jsonl(f"{D}/ocean/chat.jsonl"))
    write(a.out, "songs", "train", jsonl(f"{D}/songs/chat.jsonl"))
    for name in ("memory", "selfname"):
        write(a.out, name, "train", [r for p in sorted(glob.glob(f"{D}/{name}/out_*.jsonl")) for r in jsonl(p)])

    index = json.loads(git_bytes(a.ref, f"{LIB}/index.json"))
    runs = {}
    for r in index["runs"]:
        runs.setdefault(r["train_hash"], []).append(r["run"])
    lib, lib_q = [], []
    for h, info in index["datasets"].items():
        rows = [json.loads(line) for line in gzip.decompress(git_bytes(a.ref, f"{LIB}/{info['file']}")).decode().splitlines()]
        for r in rows:
            r = {"snapshot": h[:12], "training_set": info["path"], "runs": runs.get(h, []), **r}
            (lib_q if is_qwen(r) else lib).append(library_row(r))
    lib_split = {s: [r for r in lib if r["snapshot"] == s] for s in dict.fromkeys(r["snapshot"] for r in lib)}
    write(a.out, "v52_library", "train", lib)
    write(a.out, "v52_release_sample", "train", lib_split["f847cbc90a18"])
    write(a.out, "qwen25_research", "v52_library", lib_q)
    for view in ("original", "lowercase"):
        rows = [json.loads(line) for line in git_bytes(a.ref, f"{LIB}/carry-forward-{view}.jsonl").decode().splitlines() if line]
        write(a.out, "carry_forward", view, [library_row(r) for r in rows if not is_qwen(r)])
        write(a.out, "qwen25_research", f"carry_forward_{view}", [library_row(r) for r in rows if is_qwen(r)])

    contracts = [("v6", s, os.path.join(a.v6, f"{n}.json")) for s, n in
                 (("train", "train_A"), ("development", "development"), ("historical", "historical"))] if a.v6 else []
    contracts += [("v7", "train", a.v7)] if a.v7 else []
    qreplies = {t["content"].lower() for r in qwen25 for t in r["turns"] if t["role"] == "assistant"}
    for config, split, path in contracts:
        with open(path) as f:
            rows = json.load(f)["rows"]
        bad = [r["uid"] for r in rows for t in r["turns"] if t["role"] == "assistant" and t["content"].lower() in qreplies]
        assert not bad, f"{config} {split}: {len(bad)} rows repeat a Qwen2.5-3B reply, e.g. {bad[:3]}"
        write(a.out, config, split, [v6_row(r) for r in rows])

    with open(os.path.join(HERE, "hf", "dataset_card.md")) as f:
        body = f.read()
    with open(os.path.join(a.out, "README.md"), "w") as f:
        f.write(card_header(os.path.join(a.out, "data")) + body)
    shutil.copy(os.path.join(HERE, "hf", "LICENSE-QWEN"), os.path.join(a.out, "LICENSE-QWEN"))


if __name__ == "__main__":
    main()
