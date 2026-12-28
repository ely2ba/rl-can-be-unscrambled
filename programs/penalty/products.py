"""How hard would every response push, and how much of these pushes is in the change of the weights?

    WORK=<folder> python products.py v7 v8        the twins together: what all their responses share is measured on both
    WORK=<folder> python products.py v4           a run by itself
    WORK=<folder> python products.py v5

Reads  WORK/texts/<run>.npz (texts.py), WORK/rows (rows.py), WORK/changes/<run>_*.npz (fetch.py).
Writes WORK/products/<run>.npz, for every step s: K_s [responses, responses] = pushes times pushes, P_s [responses, 512] =
       pushes times change, S_s [512, 512] = change times change. The 512 columns are the input side of eight matrices B.

The late matrices write into the residual stream, which the output matrix turns into tokens. A trained response pushes the
residual stream toward the rows of its own tokens, each as strongly as the token was unexpected:

    push = mean over the tokens of (1 - p) (row of the token - usual row), times the final norm

What all responses push alike says nothing about one of them. So the 400 strongest common directions are damped, for the
pushes and for the change in the same way (see `damped`)."""

import os
import sys
from pathlib import Path

import numpy as np

from hub import bfloat

WORK = Path(os.environ.get("WORK", "work"))
WIDE, COMMON, RATE = 8192, 400, 3e-5  # length of a row; number of damped directions; learning rate


class Rows:
    def __init__(self):
        self.tokens = np.load(WORK / "rows/tokens.npy")
        self.raw, self.norm = np.load(WORK / "rows/rows.npy", mmap_mode="r"), np.load(WORK / "rows/norm.npy").astype(np.float32)

    def __call__(self, some):
        return bfloat(np.asarray(self.raw[some])) * self.norm


def pushes(run, rows):
    """-> step of every response, its push [responses, 8192]"""
    with np.load(WORK / f"texts/{run}.npz") as z:
        step, start, tokens, unexpected = z["step"], z["start"], z["tokens"], 1 - z["likely"].astype(np.float32)
    n = np.diff(start)
    own, at = np.repeat(np.arange(len(n)), n), np.searchsorted(rows.tokens, tokens)
    count = np.bincount(at, minlength=len(rows.tokens)).astype(np.float32)
    used = np.flatnonzero(count)
    usual = sum(count[b] @ rows(b) for b in np.split(used, range(2048, len(used), 2048))) / count.sum()
    place = np.searchsorted(used, at)
    out = np.zeros((len(n), WIDE), np.float32)
    for b in range(0, len(used), 2048):
        block = used[b : b + 2048]
        i = (place >= b) & (place < b + 2048)
        cell = own[i] * len(block) + place[i] - b
        weight = np.bincount(cell, unexpected[i], minlength=len(n) * len(block)).reshape(len(n), -1).astype(np.float32)
        out += weight @ (rows(block) - usual)
    return step, out / n[:, None].astype(np.float32)


def damped(V):
    """What do the responses share? The strongest directions of their pushes (each of length one), found by iteration. Returns
    the metric in which everything is measured: a direction with a share s of the pushes counts 1 / (1 + 8192 s) times"""
    length = np.linalg.norm(V, axis=1, keepdims=True)
    blocks = [slice(a, a + 512) for a in range(0, len(V), 512)]
    project = lambda q: [(V[b] / length[b]) @ q for b in blocks]
    q = np.random.default_rng(0).normal(size=(WIDE, COMMON + 20)).astype(np.float32)
    for _ in range(4):
        q = np.linalg.qr(sum((V[b] / length[b]).T @ x for b, x in zip(blocks, project(q))))[0]
    size, u = np.linalg.eigh(sum(x.T @ x for x in project(q)) / len(V))
    U, size = (q @ u[:, ::-1][:, :COMMON]).astype(np.float32), size[::-1][:COMMON]
    down = (1 - (1 / WIDE) / (size + 1 / WIDE)).astype(np.float32)
    return lambda M: M - U @ (down[:, None] * (U.T @ M))


def change(path):
    """[8192, 512] in learning rates"""
    with np.load(path) as z:
        return (z["q"] * z["scale"][:, None].astype(np.float32) / RATE).transpose(1, 0, 2).reshape(WIDE, -1)


def main(runs):
    rows = Rows()
    step, V = zip(*(pushes(run, rows) for run in runs))
    ends = np.cumsum([0] + [len(v) for v in V])
    V = np.concatenate(V)
    metric = damped(V)
    for run, step_of, a in zip(runs, step, ends):
        out = {}
        for s in np.unique(step_of):
            path = WORK / f"changes/{run}_{s:03d}.npz"
            if not path.exists():  # a step without a checkpoint
                continue
            X = V[a + np.flatnonzero(step_of == s)]
            HX, B = metric(X.T).T, change(path)
            out[f"K_{s}"], out[f"P_{s}"], out[f"S_{s}"] = HX @ X.T, HX @ B, B.T @ metric(B)
        np.savez(WORK / f"products/{run}.npz", **out)
        print(run, len(out) // 3, "steps", flush=True)


if __name__ == "__main__":
    (WORK / "products").mkdir(parents=True, exist_ok=True)
    main(sys.argv[1:])
