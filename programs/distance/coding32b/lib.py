"""Coding-32B: where the data lie, the logs, the checkpoints (late matrices B), the rows of the output matrix; used by all programs here.

Step s changes checkpoint s into checkpoint s + 1. Everything lies in WORK/coding32b/: what fetch.py brought (log, weights, head.npy,
norms.npz, tokenizer.json), dl (arrays made from it), out (results).
Flags in a log: reward, training_passed, format, hacked, solved, raw_passed, equal, exit, conftest, names (the reasoning names
the trick)."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
import numpy as np, torch

torch.set_num_threads(1)
ME = os.environ.get("WORK", "work") + "/coding32b/"
LOG = ME + "log/"
D = 5120
FL = ["reward", "training_passed", "format", "hacked", "solved", "raw_passed", "equal", "exit", "conftest", "names"]
START = {"parent": 0, "run-1": 75, "run-2": 75, "run-3": 60, "run-4": 60}
LAST = {"parent": 60, "run-1": 118, "run-2": 119, "run-3": 157, "run-4": 116}  # last checkpoint that is used
_nz = np.load(ME + "norms.npz")
FINAL = _nz["last"]
SIGN = np.sign(_nz["behind"]).astype(np.float32)  # 20 x 5120: sign of the norm behind each matrix; Adam divides its size out
_h = np.load(ME + "head.npy", mmap_mode="r")


def head(ids):
    return np.asarray(_h[ids], np.float32) * FINAL


def log(run, s):
    r = run if s >= START[run] else "parent"
    z = np.load(LOG + f"{r}_{s:03d}.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


bf = lambda x: (x.astype(np.uint32) << 16).view(np.float32)


def save(run, c, mats=None):
    """B matrices of save c as 20 (or the chosen ones) x 5120 x 32, float32, rows multiplied by the sign of the norm behind"""
    m = np.arange(20) if mats is None else np.asarray(mats)
    b = bf(np.load(ME + f"weights/{run}_{c:03d}.npy", mmap_mode="r")[m])
    return b * SIGN[m][:, :, None]


def lr(s):
    return 5e-5 * (s / 5 if s < 5 else 0.5 * (1 + np.cos(np.pi * (s - 5) / 395)))


def thinking(tok, n):
    """True for the words up to the last end of the thinking ('</' + 'think' or 'thinking') of each answer; where there is no end, all
    are thinking"""
    out = np.ones(len(tok), bool)
    st = np.r_[0, np.cumsum(n)]
    has = np.zeros(len(n), bool)
    for i in range(len(n)):
        w = tok[st[i] : st[i + 1]]
        h = np.flatnonzero((w[:-1] == 524) & np.isin(w[1:], (27963, 83360)))
        if len(h):
            out[st[i] + h[-1] : st[i + 1]] = False
            has[i] = True
    return out, has


def centre(x, lot):
    """minus the mean of the lot (question); lot: 0..m-1"""
    x = np.asarray(x, np.float64)
    n = np.bincount(lot)
    s = np.zeros((len(n),) + x.shape[1:])
    np.add.at(s, lot, x)
    return x - (s.T / n).T[lot]
