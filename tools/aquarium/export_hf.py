"""Build the Hugging Face folder for an Aquarium release from its browser int8 file.

    python3 tools/aquarium/export_hf.py SRC OUT

SRC holds the files the live page serves (guppy.bin, tokenizer.json, personas.json,
release.json). The v5.2 float checkpoint no longer exists, so the published float weights
are the int8 rows times their per-row scales: the same numbers the browser computes with.
Writes model.safetensors, config.json, tokenizer.json, personas.json, release.json,
web/guppy.bin, chat.py, and README.md (from hf/model_card.md).
"""

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys

import numpy as np
import torch
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def read_bin(path):
    buf = open(path, "rb").read()
    n = struct.unpack("<I", buf[:4])[0]
    head = json.loads(buf[4:4 + n])
    base = 4 + n
    sd = {}
    for t in head["tensors"]:
        shape, count = t["shape"], int(np.prod(t["shape"]))
        if t["dtype"] == "int8":
            q = np.frombuffer(buf, np.int8, count, base + t["offset"]).reshape(shape).astype(np.float32)
            s = np.frombuffer(buf, np.float32, shape[0], base + t["scale"])
            w = q * s[:, None]
        else:
            w = np.frombuffer(buf, np.float32, count, base + t["offset"]).reshape(shape)
        sd[t["name"]] = torch.from_numpy(w.copy())
    return head["config"], sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    a = ap.parse_args()
    release = json.load(open(os.path.join(a.src, "release.json")))
    for f, key in (("guppy.bin", "model_sha256"), ("tokenizer.json", "tokenizer_sha256")):
        assert sha(os.path.join(a.src, f)) == release[key], f"{f} does not match release.json"

    config, sd = read_bin(os.path.join(a.src, "guppy.bin"))
    sys.path.insert(0, os.path.join(HERE, "hf"))
    from chat import Aquarium  # noqa: E402
    Aquarium(config).load_state_dict(sd)  # strict: every tensor present and shaped right

    os.makedirs(os.path.join(a.out, "web"), exist_ok=True)
    save_file(sd, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt", "version": release["version"]})
    json.dump({"model_type": "aquarium", **config}, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    for f in ("tokenizer.json", "personas.json", "release.json"):
        shutil.copy(os.path.join(a.src, f), os.path.join(a.out, f))
    shutil.copy(os.path.join(a.src, "guppy.bin"), os.path.join(a.out, "web", "guppy.bin"))
    shutil.copy(os.path.join(HERE, "hf", "chat.py"), os.path.join(a.out, "chat.py"))
    shutil.copy(os.path.join(HERE, "hf", "model_card.md"), os.path.join(a.out, "README.md"))
    n = sum(v.numel() for v in sd.values())
    print(f"{a.out}: {n:,} params, version {release['version']}")


if __name__ == "__main__":
    main()
