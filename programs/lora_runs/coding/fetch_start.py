"""Fetches from the start model the weights of all normalizations, and the rows of the output matrix for the words that count.

    python fetch_start.py norms          python fetch_start.py head        (after word_tables.py count)

reads   allenai/Olmo-3.1-32B-Instruct-SFT on Hugging Face (ranges of bytes, 0.3 GB)
writes  WORK/coding/in/norms.npz, head.npy (half precision)"""

import json
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("WORK", "work"))

W = f"{WORK}/coding/"
from net import get

U = "https://huggingface.co/allenai/Olmo-3.1-32B-Instruct-SFT/resolve/152782ecc41a86c5cbe3fb6afa68bd90934de48a/"
idx = json.loads(get(U + "model.safetensors.index.json"))["weight_map"]


def header(url):
    b, u = get(url, (0, 8), final_url=True)
    n = struct.unpack("<Q", b)[0]
    return json.loads(get(u, (8, 8 + n))), 8 + n, u


def arr(b, dt):
    if dt == "F32":
        return np.frombuffer(b, "<f4")
    if dt == "F16":
        return np.frombuffer(b, "<f2").astype(np.float32)
    if dt == "BF16":
        return (np.frombuffer(b, "<u2").astype(np.uint32) << 16).view(np.float32)
    raise ValueError(dt)


if sys.argv[1] == "norms":
    want = ["model.norm.weight"] + [
        f"model.layers.{l}.{k}.weight" for l in range(64) for k in ("post_attention_layernorm", "post_feedforward_layernorm")
    ]
    by = {}
    out = {}
    for k in want:
        by.setdefault(idx[k], []).append(k)
    for sh in sorted(by):
        h, o, u = header(U + sh)
        for k in by[sh]:
            a, b = h[k]["data_offsets"]
            out[k] = arr(get(u, (o + a, o + b)), h[k]["dtype"]).astype(np.float32)
            assert out[k].shape == (5120,)
        print(sh, len(by[sh]), h[by[sh][0]]["dtype"], flush=True)
    np.savez(
        W + "in/norms.npz",
        final=out["model.norm.weight"],
        o=np.array([out[f"model.layers.{l}.post_attention_layernorm.weight"] for l in range(64)]),
        d=np.array([out[f"model.layers.{l}.post_feedforward_layernorm.weight"] for l in range(64)]),
    )
if sys.argv[1] == "head":
    ids = np.load(W + "in/words.npz")["ids"]
    t = time.time()
    h, o, u = header(U + idx["lm_head.weight"])
    e = h["lm_head.weight"]
    print(e, len(ids), "rows wanted")
    a, b = e["data_offsets"]
    n, d = e["shape"]
    rb = (b - a) // n
    out = np.zeros((len(ids), d), np.float16)
    step = 4096

    def part(r0):
        r1 = min(n, r0 + step)
        m = (ids >= r0) & (ids < r1)
        if not m.any():
            return
        x = arr(get(u, (o + a + r0 * rb, o + a + r1 * rb)), e["dtype"]).reshape(-1, d)[ids[m] - r0]
        out[m] = x.astype(np.float16)

    with ThreadPoolExecutor(2) as ex:
        list(ex.map(part, range(0, n, step)))
    assert (np.abs(out).sum(1) > 0).all() and np.isfinite(out).all()
    np.save(W + "in/head.npy", out)
    print("done", out.shape, round(time.time() - t), "s; row length mean", np.linalg.norm(out.astype(np.float32), axis=1).mean())
