"""The main directions in which the rows of the output matrix changed, in four intervals. No log and no reward is read.

One pass over two matrices gives the sketch Y = D'(D O): D = change of the rows, O = 128 random directions (Nystroem's method). It is
made twice: for the rows of words that were in view in the interval (A), and for words that never were in view in the whole run (B), whose
rows drift although nothing was learned about them.

Reads  lm_head.weight of eight checkpoints (1.6 GB each), WORK/repair32/emb_*.npz (tables.py)
Writes WORK/repair32/axes.npz: 19_A, 19_B, 69_A ... 179_B, each 5,120 x 6, the six strongest directions. 2.5 GB of memory, five minutes."""

import time

import numpy as np
from common import D, V, W
from flow import matrix
from net2 import bf

B, HEAD = 2048, "lm_head.weight"
O = np.random.default_rng(5).standard_normal((D, 128)).astype(np.float32)


def top(Y, k=6):
    """sketch -> the k strongest directions"""
    Y, wide = Y.astype(np.float32).astype(np.float64), O.astype(np.float64)
    nu = 1e-10 * np.linalg.norm(Y)
    Y2 = Y + nu * wide
    C = wide.T @ Y2
    C = (C + C.T) / 2
    w, U = np.linalg.eigh(C)
    w = np.maximum(w, w.max() * 1e-9)
    return np.linalg.svd(Y2 @ (U / np.sqrt(w)), full_matrices=False)[0][:, :k]


if __name__ == "__main__":
    never = np.load(W + "emb_179.npz")["fp"] == np.load(W + "emb_0.npz")["fp"]
    out, t0 = {}, time.time()
    for a, b in ((9, 19), (59, 69), (109, 119), (169, 179)):
        f1, old = matrix(a, HEAD), np.empty((V, D), np.uint16)
        for i in range(0, V, B):
            j = min(V, i + B)
            old[i:j] = np.frombuffer(f1.exactly((j - i) * D * 2), np.uint16).reshape(j - i, D)
        f2, moved = matrix(b, HEAD), np.load(W + f"emb_{b}.npz")["n"] > 0
        group = np.where(moved, 0, np.where(never, 1, 2))
        Y = np.zeros((2, D, 128), np.float64)
        for i in range(0, V, B):
            j = min(V, i + B)
            d = bf(np.frombuffer(f2.exactly((j - i) * D * 2), np.uint16).reshape(j - i, D)) - bf(old[i:j])
            for k in range(2):
                q = group[i:j] == k
                if q.any():
                    Y[k] += d[q].T @ (d[q] @ O)
        out |= {f"{b}_{name}": top(y) for name, y in zip("AB", Y)}
        print(a, b, f"{time.time() - t0:.0f} s", flush=True)
    np.savez(W + "axes.npz", **out)
