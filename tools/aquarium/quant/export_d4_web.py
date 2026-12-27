"""Pack a tuned d4 catalog payload (stage4_tune.py --payload) into a browser binary.

    AQ_QUANT_CKPT=runs/aq-chat-v5-noun-cont/final.pt python3 tools/aquarium/quant/export_d4_web.py \
      runs/quant-d4/v5noun-d4k4096-tuned600.pt runs/quant-d4/guppy_d4.bin --check --reference runs/quant-d4/ref.json

Layout (format "guppy-d4-v1", same 4-byte header length + JSON header as guppy.bin):
  catalog      K x 4 float16, shared by every target grid
  d4 tensors   12-bit shape indices packed two per 3 bytes, a float16 scale per row,
               int8 sign vectors for the output (u) and input (r) rotations
  pos_emb      int8 per row + float32 row scales, exactly as in guppy.bin
  small        biases and LayerNorms as float16

guppy.js expands the d4 tensors at load: catalog lookup, row scale, block-128 Hadamard on
both sides, signs, then int8 per row, so the runtime after loading is unchanged.
--check decodes the written file the same way in numpy and scores it on the held-out set.
"""
import argparse
import json
import os
import struct
import sys

import numpy as np
import torch

BLOCK = 128


def signs(n, seed):
    """The same sign vectors as quantlib.block_rotation (torch's generator, so stored)."""
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(0, 2, (n,), generator=g) * 2 - 1).to(torch.int8).numpy()


def pack12(codes):
    c = codes.astype(np.uint16).reshape(-1)
    if len(c) % 2:
        c = np.append(c, 0)
    a, b = c[0::2].astype(np.uint32), c[1::2].astype(np.uint32)
    out = np.empty((len(a), 3), np.uint8)
    out[:, 0] = a & 0xFF
    out[:, 1] = (a >> 8) | ((b & 0xF) << 4)
    out[:, 2] = b >> 4
    return out.reshape(-1)


def unpack12(raw, n):
    t = raw.reshape(-1, 3).astype(np.uint32)
    a = t[:, 0] | ((t[:, 1] & 0xF) << 8)
    b = (t[:, 1] >> 4) | (t[:, 2] << 4)
    return np.stack([a, b], 1).reshape(-1)[:n]


def fwht_rows(x):
    """In-place-style block-128 Walsh-Hadamard along the last axis, normalized."""
    r, c = x.shape
    y = x.reshape(r, c // BLOCK, BLOCK).copy()
    h = 1
    while h < BLOCK:
        y = y.reshape(r, c // BLOCK, BLOCK // (2 * h), 2, h)
        a, b = y[:, :, :, 0, :].copy(), y[:, :, :, 1, :].copy()
        y[:, :, :, 0, :], y[:, :, :, 1, :] = a + b, a - b
        h *= 2
    return (y.reshape(r, c) / np.sqrt(BLOCK)).astype(np.float32)


def expand(codes, cat, row_scale, su, sr):
    """What guppy.js does at load, in float32: W = diag(su) B (C[codes] * s) B diag(sr)."""
    r = len(row_scale)
    W = cat[codes].reshape(r, -1) * row_scale[:, None]
    W = fwht_rows(W)          # right-multiply by B (symmetric)
    W = fwht_rows(W.T).T      # left-multiply by B
    return (W * su[:, None].astype(np.float32) * sr[None, :].astype(np.float32)).astype(np.float32)


def int8_rows(W):
    s = np.abs(W).max(1) / 127.0
    s[s == 0] = 1.0
    s = s.astype(np.float32)
    return np.clip(np.round(W / s[:, None]), -127, 127).astype(np.int8), s


def read(path):
    buf = open(path, "rb").read()
    n = struct.unpack("<I", buf[:4])[0]
    header = json.loads(buf[4:4 + n])
    return header, memoryview(buf)[4 + n:]


def decode_file(path):
    """numpy mirror of guppy.js readWeights for guppy-d4-v1: returns float32 tensors as the
    runtime sees them (targets already re-rounded to int8 per row)."""
    header, body = read(path)
    K, d = header["K"], header["d"]
    cat = np.frombuffer(body, "<f2", K * d, header["catalog_offset"]).astype(np.float32).reshape(K, d)
    out = {}
    for t in header["tensors"]:
        shape, nel = t["shape"], int(np.prod(t["shape"]))
        if t["dtype"] == "d4":
            r, c = shape
            n = r * c // d
            codes = unpack12(np.frombuffer(body, np.uint8, (n + 1) // 2 * 3, t["offset"]), n)
            rs = np.frombuffer(body, "<f2", r, t["scale"]).astype(np.float32)
            su = np.frombuffer(body, np.int8, r, t["u_sign"])
            sr = np.frombuffer(body, np.int8, c, t["r_sign"])
            q, s = int8_rows(expand(codes, cat, rs, su, sr))
            out[t["name"]] = q.astype(np.float32) * s[:, None]
        elif t["dtype"] == "int8":
            q = np.frombuffer(body, np.int8, nel, t["offset"]).reshape(shape).astype(np.float32)
            out[t["name"]] = q * np.frombuffer(body, "<f4", shape[0], t["scale"])[:, None]
        else:
            out[t["name"]] = np.frombuffer(body, "<f2", nel, t["offset"]).astype(np.float32).reshape(shape)
    return header, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("payload")
    ap.add_argument("output")
    ap.add_argument("--check", action="store_true", help="decode the file and score it")
    ap.add_argument("--reference", help="write Python logits for a 32-token parity check")
    a = ap.parse_args()
    ck = torch.load(a.payload, map_location="cpu", weights_only=False)
    assert ck["format"] == "d4" and ck["rotation_seed"] == 0 and ck["rotation_block"] == BLOCK
    K, d = ck["K"], ck["d"]
    assert K <= 4096 and d == 4
    blobs, offset = [], 0

    def put(arr):
        nonlocal offset
        raw = np.ascontiguousarray(arr).tobytes()
        raw += b"\0" * (-len(raw) % 4)
        blobs.append(raw)
        start, offset = offset, offset + len(raw)
        return start

    catalog_offset = put(ck["catalog"].numpy().astype("<f2"))
    tensors = []
    for name, codes in ck["codes"].items():
        rows, chunks = codes.shape
        tensors.append({"name": name, "dtype": "d4", "shape": [rows, chunks * d],
                        "offset": put(pack12(codes.numpy())),
                        "scale": put(ck["row_scale"][name].numpy().astype("<f2")),
                        "u_sign": put(signs(rows, 1)), "r_sign": put(signs(chunks * d, 2))})
    pos = ck["pos_codes"].numpy().astype("i1")
    tensors.append({"name": "pos_emb.weight", "dtype": "int8", "shape": list(pos.shape),
                    "offset": put(pos), "scale": put(ck["pos_scales"].numpy().astype("<f4"))})
    for name, v in ck["small"].items():
        arr = v.numpy().astype("<f2")
        tensors.append({"name": name, "dtype": "float16", "shape": list(arr.shape), "offset": put(arr)})
    header = json.dumps({"format": "guppy-d4-v1", "config": ck["config"], "K": K, "d": d,
                         "rotation_block": BLOCK, "catalog_offset": catalog_offset, "tensors": tensors},
                        separators=(",", ":")).encode()
    header += b" " * (-(len(header) + 4) % 4)
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    with open(a.output, "wb") as f:
        f.write(struct.pack("<I", len(header)))
        f.write(header)
        for b in blobs:
            f.write(b)
    print(f"{a.output}: {os.path.getsize(a.output):,} bytes, {len(tensors)} tensors")

    if a.check or a.reference:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from quantlib import model_from, reply, score
        _, dec = decode_file(a.output)
        sd = {k: torch.from_numpy(v.copy()) for k, v in dec.items()}
        m = model_from(sd)
        if a.check:
            print(f"decoded file, as the browser runs it: held-out loss {score(m):.4f} | {reply(m)!r}")
        if a.reference:
            m.eval()  # reply() samples through train_aq.sample, which leaves the model in train mode
            ids =[(100 + i * 17) % m.config.vocab_size for i in range(32)]
            with torch.no_grad():
                logits = m(torch.tensor([ids]))[0][0]
            json.dump({"ids": ids, "logits": logits.tolist()}, open(a.reference, "w"))
            print(f"reference logits -> {a.reference}")


if __name__ == "__main__":
    main()
