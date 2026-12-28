"""The output matrix of the start model and of all 18 checkpoints: how far did every row move, seen along 24 fixed directions?

The 24 directions span the strongest ones of four intervals (axis.py). They were found without a log and without a reward.

Reads  lm_head.weight of each of them (1.6 GB each, as a stream; only one old matrix is held in memory), WORK/repair32/axes.npz
Writes WORK/repair32/basis.npy (5,120 x 24) and head_<step>.npz, one entry for every row (word): y = its change since the checkpoint
       before, along the 24 directions, size = length of the whole change, num = how many of the 5,120 numbers changed. For the start
       model (step 0) y and size are the row itself. 2.5 GB of memory, ten minutes."""

import os
import time

import numpy as np
from common import SAVES, D, V, W
from flow import matrix
from net2 import bf

B = 2048


def basis(X):
    """24 directions at right angles: the first ones of all intervals, then the second ones ..."""
    q = np.zeros((D, 0))
    for c in [X[key][:, k] for k in range(6) for key in sorted(X.files) if key[-1] in "AB"]:
        r = c - q @ (q.T @ c)
        r = r - q @ (q.T @ r)
        n = np.linalg.norm(r)
        if n > 0.2 and q.shape[1] < 24:
            q = np.c_[q, r / n]
    return q.astype(np.float32)


if __name__ == "__main__":
    if not os.path.exists(W + "basis.npy"):
        np.save(W + "basis.npy", basis(np.load(W + "axes.npz")))
    P = np.load(W + "basis.npy")
    steps, t0, old, have = [0, *SAVES], time.time(), None, None
    for i, st in enumerate(steps):
        out = W + f"head_{st}.npz"
        nxt = W + f"head_{steps[i + 1]}.npz" if i + 1 < len(steps) else out
        if os.path.exists(out) and os.path.exists(nxt):
            continue
        f, first = matrix(st, "lm_head.weight"), old is None or have != (steps[i - 1] if i else None)
        if old is None:
            old = np.zeros((V, D), np.uint16)
        y, size, num = np.zeros((V, P.shape[1]), np.float32), np.zeros(V, np.float32), np.zeros(V, np.int16)
        for a in range(0, V, B):
            b = min(V, a + B)
            x = np.frombuffer(f.exactly((b - a) * D * 2), np.uint16).reshape(b - a, D)
            if i == 0 or not first:
                d = bf(x) - (0 if i == 0 else bf(old[a:b]))
                y[a:b] = d @ P
                size[a:b] = np.sqrt(np.einsum("ij,ij->i", d, d))
                num[a:b] = (d != 0).sum(1) if i else 0
            old[a:b] = x
        have = st
        if i == 0 or not first:
            np.savez(out, y=y, size=size, num=num)
        print(st, f"mean length {size.mean():.2e}, numbers changed {int(num.astype(np.int64).sum())}, {time.time() - t0:.0f} s", flush=True)
