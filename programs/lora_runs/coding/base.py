"""Shared by the programs of this folder: checkpoints, rows of the output matrix, the gradient of a step, the vector of a response. A module.

Step s is the update from checkpoint s to s + 1, t = s + 1 the number of updates. lr: 5 warm-up steps, then a cosine over 400.
X(s) = [(1 - .9^t) dB_s / lr_s - .9 (1 - .9^(t-1)) dB_(s-1) / lr_(s-1)] / .1 is the gradient of step s, each number divided by
Adam's running size of it (plus what the drift of that size leaves over).

reads   WORK/coding/in/ (word_tables.py, fetch_start.py), WORK/coding/b/ (fetch_b.py)"""

import os
import sys
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("WORK", "work"))

W = f"{WORK}/coding/"
RB = W + "in/"
START = {"parent": 0, "run-1": 75, "run-2": 75, "run-3": 60, "run-4": 60}
RUNS = ["parent", "run-1", "run-2", "run-3", "run-4"]
FL = ["reward", "training_passed", "format", "hacked", "solved", "raw_passed", "equal", "exit", "conftest", "names"]
bf = lambda x: (x.astype(np.uint32) << 16).view(np.float32)


def lr(s):
    return 5e-5 * (s / 5 if s < 5 else 0.5 * (1 + np.cos(np.pi * (s - 5) / 395)))


_t = {}


def table(run):
    if run not in _t:
        z = np.load(RB + f"table_{run}.npz", allow_pickle=False)
        d = {k: z[k] for k in z.files}
        d["start"] = np.r_[np.searchsorted(d["s"], d["steps"]), len(d["s"])]
        _t[run] = d
    return _t[run]


def path(run, c):
    r = "parent" if c <= START[run] and run != "parent" else run
    for d in (W + "b/",):
        for q in (run, r) if run != r else (run,):
            f = d + f"{q}_{c:03d}.npy"
            if os.path.exists(f):
                return f
    return None


_b = {}


def B(run, c):
    if c == 0:
        return np.zeros((20, 5120, 32), np.float32)
    k = (run, c)
    if k not in _b:
        f = path(run, c)
        if f is None:
            return None
        _b[k] = bf(np.load(f)).reshape(20, 5120, 32)
        while len(_b) > 4:
            _b.pop(next(iter(_b)))
    return _b[k]


_R = [None, None, None]


def rows():
    """word rows (lm_head x final norm), mean row of the written words, norms behind the 20 matrices"""
    if _R[0] is None:
        nz = np.load(RB + "norms.npz")
        _R[0] = np.load(RB + "head.npy").astype(np.float32) * nz["final"][None].astype(np.float32)
        z = np.load(RB + "words.npz")
        c = sum(z[k].astype(np.float64) for k in ("parent", "run_1", "run_2", "run_3", "run_4"))
        _R[1] = (c / c.sum()).astype(np.float32) @ _R[0]
        _R[2] = np.array([nz[k][l] for l in range(48, 58) for k in "od"]).astype(np.float32)
    return _R


def X(run, s):
    """20 x 5120 x 32, no scaling of rows; None if a checkpoint is missing"""
    a, b = B(run, s + 1), B(run, s)
    if a is None or b is None or lr(s) == 0:
        return None
    c = lambda t: 1 - 0.9**t
    x = c(s + 1) * (a - b) / lr(s)
    if s > 0 and lr(s - 1) > 0:
        p = B(run, s - 1)
        if p is None:
            return None
        x = x - 0.9 * c(s) * (b - p) / lr(s - 1)
    return x / 0.1


def V(run, s, what="p1"):
    """64 x 5120: sum over the trained places of (1-p) (row of the written word - mean row)"""
    R, mean, _ = rows()
    t = table(run)
    i = int(np.flatnonzero(t["steps"] == s)[0])
    a, b = t["start"][i], t["start"][i + 1]
    M = np.zeros((64, len(R)), np.float32)
    M[t["a"][a:b], t["w"][a:b]] = t[what][a:b]
    return M @ R - M.sum(1)[:, None] * mean[None]


def center(x, g, m):
    """minus the mean of the trained answers of the same problem; rows of untrained answers become nan"""
    y = np.full(np.shape(x), np.nan)
    for k in np.unique(g):
        q = (g == k) & m
        if q.any():
            y[q] = x[q] - np.mean(x[q], 0)
    return y
