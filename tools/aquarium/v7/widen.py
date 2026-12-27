"""Widen every feed-forward layer of a checkpoint without changing what it computes.

    python -m tools.aquarium.v7.widen IN.pt OUT.pt 864

New hidden units read the input with small random weights and write zeros, so the output is the same
until training moves the new output weights.
"""
import sys
from pathlib import Path

import torch

from .. import train_aq as aq


def main():
    source, out, width = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
    if out.exists():
        sys.exit(f"{out} exists")
    ck = torch.load(source, map_location="cpu", weights_only=False)
    config = {**ck["config"], "dropout": 0.0}
    old = aq.GuppyLM(aq.GuppyConfig(**config)).eval()
    old.load_state_dict(ck["model"])
    torch.manual_seed(77)
    new = aq.GuppyLM(aq.GuppyConfig(**{**config, "ffn_hidden": width})).eval()
    state, was = new.state_dict(), config["ffn_hidden"]
    for name, value in ck["model"].items():
        if name.endswith("ffn.up.weight") or name.endswith("ffn.up.bias"):
            state[name][:was] = value
        elif name.endswith("ffn.down.weight"):
            state[name][:, :was] = value
            state[name][:, was:] = 0
        else:
            state[name] = value.clone()
    new.load_state_dict(state)
    ids = torch.randint(3, config["vocab_size"], (4, 256))
    with torch.no_grad():
        gap = (old(ids)[0] - new(ids)[0]).abs().max().item()
    count = [sum(p.numel() for p in m.parameters()) for m in (old, new)]
    print("params", *count, "added", count[1] - count[0], "largest logit difference", gap)
    if gap > 1e-3:
        sys.exit("the widened model does not match")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": new.state_dict(), "config": {**ck["config"], "ffn_hidden": width}, "widened_from": source}, out)


if __name__ == "__main__":
    main()
