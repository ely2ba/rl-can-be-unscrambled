"""Shared by the programs of this folder: checkpoints, rows of the output matrix, the weight of each step in the change between two
checkpoints, the trainer's record. A module.

Matrices: o_proj and down_proj of layers 48 to 63 in the order (48 o, 48 d, 49 o, ...). Step s = change from checkpoint s to s + 1.

reads   WORK/coding/in/ (norms, output matrix, word list: ../coding/), WORK/tests/b/ (fetch_b.py), WORK/tests/state_<run>.json"""

import os
import sys
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("WORK", "work"))

R0 = f"{WORK}/coding/in/"
LOG = f"{WORK}/logs/coding/"
ME = f"{WORK}/tests/"
BETA = 0.9
D = 5120


def bf(x):
    return (x.astype(np.uint32) << 16).view(np.float32)


MATS = np.arange(
    20
)  # which of the 32 matrices (layers 48..63, o_proj then down_proj) the programs use; 20 = layers 48-57 as in the programs of ../coding


def setmats(m):
    global MATS
    MATS = np.asarray(m)


def B(run, c):
    """B matrices of a checkpoint, len(MATS) x 5120 x 32. Run-3 goes on from the parent at 60"""
    if c == 0:
        return np.zeros((len(MATS), D, 32), np.float32)
    if run.startswith("inst"):
        return bf(np.load(ME + f"b/{run[4:]}_{c:03d}.npy").reshape(32, D, 32)[MATS])
    q = run if os.path.exists(ME + f"b/{run}_{c:03d}.npy") else "parent"
    x = []
    if (MATS < 20).any():
        x.append(np.load(ME + f"b/{q}_{c:03d}.npy").reshape(20, D, 32)[MATS[MATS < 20]])
    if (MATS >= 20).any():
        x.append(np.load(ME + f"b2/{q}_{c:03d}.npy").reshape(12, D, 32)[MATS[MATS >= 20] - 20])
    return bf(np.concatenate(x))


_nz = np.load(R0 + "norms.npz")
GAM = np.array([[_nz[k][l] for k in "od"] for l in range(48, 64)]).reshape(32, D).astype(np.float32)
FINAL = _nz["final"].astype(np.float32)
_R = None


def rows():
    """word rows: lm_head x final norm"""
    global _R
    if _R is None:
        _R = np.load(R0 + "head.npy").astype(np.float32) * FINAL[None]
    return _R


def mean_row(keys=None):
    z = np.load(R0 + "words.npz")
    c = sum(z[k].astype(np.float64) for k in z.files if k != "ids" and (keys is None or k in keys))
    return (c / c.sum()).astype(np.float32) @ rows()


def table(run):
    z = np.load(R0 + f"table_{run}.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def center(x, g, m):
    """take out the mean inside each problem, over the answers with loss; returns only these"""
    y = np.array(x, np.float64)
    for k in np.unique(g):
        q = (g == k) & m
        if q.any():
            y[g == k] -= y[q].mean(0)
    return y[m]


def weights(saves, lr, beta=BETA):
    """saves: checkpoints c0<c1<... ; lr[s] for every step s from first to last. Returns W[n,s] : change n (c_n -> c_n+1) = sum_s W[n,s] g_s, for steps s from 0 to the last one"""
    S = saves[-1]
    W = np.zeros((len(saves) - 1, S))
    for n in range(len(saves) - 1):
        for j in range(saves[n], saves[n + 1]):
            s = np.arange(j + 1)
            W[n, s] += lr[j] * (1 - beta) * beta ** (j - s)
    return W


def cut(W, saves):
    """X_n = change n - rho_n x change n-1, so that everything older than stretch n-1 falls out. Returns rho, weights of X (first row: nothing to take away)"""
    U = W.copy()
    rho = np.zeros(len(W))
    for n in range(1, len(W)):
        q = saves[n - 1] - 1  # a step before stretch n-1
        rho[n] = W[n, q] / W[n - 1, q] if q >= 0 else 0
        U[n] = W[n] - rho[n] * W[n - 1]
        U[n, : max(saves[n - 1], 0)] = 0
    return rho, U


def record(run):
    """the trainer's own record: gradient size and learning rate of every step"""
    import json

    h = [x for x in json.load(open(ME + f"state_{run}.json"))["log_history"] if "grad_norm" in x]
    return {k: np.array([x[k] for x in h], float) for k in ("grad_norm", "learning_rate", "reward", "frac_reward_zero_std")}


def pace(gn, lr, b2=0.999, b1=0.9):
    """what one unit of momentum moves at step s: lr / root of Adam's second moment (its size from the recorded gradient sizes), with the bias corrections"""
    v = 0
    o = []
    for s in range(len(gn)):
        v = b2 * v + (1 - b2) * gn[s] ** 2
        o.append(lr[s] / np.sqrt(v / (1 - b2 ** (s + 1))) / (1 - b1 ** (s + 1)))
    return np.array(o)
