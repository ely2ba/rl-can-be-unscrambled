"""Input embedding of the start model and of all 18 checkpoints: which rows changed, and by how much.

Reads  model.embed_tokens.weight of each of them (1.6 GB each, as a stream; only one old matrix is held in memory)
Writes WORK/repair32/emb_<step>.npz, one entry for every row (word): fp = an 8-byte fingerprint, n = how many of its 5,120 numbers
       differ from the checkpoint before, size = length of the change. No file of the log and no reward is read.
Needs numpy, 2.5 GB of memory, about ten minutes at 50 MB a second."""

import os
import time

import numpy as np
from common import SAVES, D, V, W
from flow import matrix
from net2 import bf

B = 2048
steps, out = [0, *SAVES], W + "emb"
mul = np.random.default_rng(20261224).integers(0, 2**63, D // 4, dtype=np.int64).astype(np.uint64) * 2 + 1
t0 = time.time()
old, have = None, None
os.makedirs(W, exist_ok=True)
for i, st in enumerate(steps):
    if os.path.exists(f"{out}_{st}.npz") and (i + 1 == len(steps) or os.path.exists(f"{out}_{steps[i + 1]}.npz")):
        continue
    fl = matrix(st, "model.embed_tokens.weight")
    fp, n, size = np.zeros(V, np.uint64), np.zeros(V, np.int32), np.zeros(V, np.float32)
    first = old is None or have != (steps[i - 1] if i else None)
    if old is None:
        old = np.zeros((V, D), np.uint16)
    for a in range(0, V, B):
        b = min(V, a + B)
        x = np.frombuffer(fl.exactly((b - a) * D * 2), np.uint16).reshape(b - a, D)
        with np.errstate(over="ignore"):
            fp[a:b] = (x.reshape(b - a, -1).view(np.uint64) * mul).sum(1, dtype=np.uint64)
        if not first:
            c = x != old[a:b]
            k = c.sum(1)
            n[a:b] = k
            q = np.flatnonzero(k)
            if len(q):
                d = bf(x[q]) - bf(old[a:b][q])
                size[a:b][q] = np.sqrt((d.astype(np.float64) ** 2).sum(1))
        old[a:b] = x
    have = st
    if not (first and i):
        np.savez(f"{out}_{st}.npz", fp=fp, n=n, size=size)
    print(
        f"{st}: {int((n > 0).sum())} rows changed since the checkpoint before, {int(n.sum())} numbers, {time.time() - t0:.0f} s", flush=True
    )
