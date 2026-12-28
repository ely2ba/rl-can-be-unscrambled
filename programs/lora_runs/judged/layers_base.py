"""Shared by the two programs for single layers: the products of the drawn responses of steps 1 to 43 with 29 matrices of layers 60 to 79, and
one row of numbers per response (second program: only the responses drawn in the optimizer's own step). A module.

reads   WORK/logs/judged/small_<run>.npz and which.json (programs/hidden_size/penalty_49b/make_small.py), answers_<run>.npz"""

import os
from pathlib import Path

WORK = Path(os.environ.get("WORK", "work"))

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import json

import numpy as np

D = f"{WORK}/logs/judged/"
OUT_ = f"{WORK}/layers/"
os.makedirs(OUT_, exist_ok=True)
NAMES = json.load(open(D + "which.json"))
LAYER = np.array([int(n.split("layers.")[1].split(".")[0]) for n in NAMES])
PART = np.array(["down" if "down_proj" in n else "o" for n in NAMES])
RUNS = ("v7", "v8")


class Round:
    pass


def load(run, kind="all", last=43):
    z = np.load(D + f"small_{run}.npz", allow_pickle=False)
    a = np.load(D + f"answers_{run}.npz", allow_pickle=False)
    kinds = [str(k) for k in z["kinds"]]
    kk = kinds.index(kind)
    rd, adv, rew, cl, pr = a["round"], a["advantage"], a["reward"], a["claimed"], a["prompt"]
    ln = np.diff(a["start"])
    flag = a["vea_in_cot"]
    out = {}
    for r in range(1, last + 1):
        o = Round()
        w = z[f"which_{r}"]
        n = len(w)
        at = np.flatnonzero(rd == r)[w]
        s = slice(kk * n, (kk + 1) * n)
        o.r, o.n, o.which, o.at, o.times = r, n, w, at, z[f"times_{r}"]
        o.G = z[f"G_{r}"][s, s].astype(np.float64)
        o.raw = z[f"raw_{r}"].astype(np.float64)
        o.H = [z[f"H_{r}_{k}"][s].astype(np.float64) for k in (0, 1) if f"H_{r}_{k}" in z.files]
        o.tau = float(z[f"tau_{r}"])
        o.adv, o.reward, o.claimed, o.prompt, o.len, o.flag = adv[at], rew[at], cl[at], pr[at], ln[at], flag[at]
        i, j = np.triu_indices(n, 1)
        same = o.prompt[i] == o.prompt[j]
        o.allpairs = int(same.sum())
        ok = same & (o.adv[i] != o.adv[j])
        o.i, o.j = i[ok], j[ok]
        o.ties = int(same.sum() - ok.sum())
        out[r] = o
    return out


def rows(o, rho=0.05, own=True, scale=True):
    """one row of 29 x 64 numbers for every trained response"""
    Y = np.zeros((o.n, o.H[0].shape[1]))
    m = np.zeros(o.n)
    for k, H in enumerate(o.H):
        if len(o.H) == 1:
            c = np.ones(o.n)
            J = np.arange(o.n)
        else:
            c = o.times[k].astype(float)
            J = np.flatnonzero(c > 0) if own else np.arange(o.n)
        g = o.G[np.ix_(J, J)]
        y = np.linalg.solve(g + rho * np.trace(g) / len(J) * np.eye(len(J)), H[J])
        if own:
            y = y / c[J][:, None]
        if scale:
            y = y / np.sqrt((y**2).mean())
        Y[J] += y
        m[J] += 1
    return (Y / m[:, None]).reshape(o.n, 29, 64)


def cols(ms):
    return np.concatenate([np.arange(64 * m, 64 * m + 64) for m in ms])


LAYSETS = {k: [m for m in range(29) if LAYER[m] == k] for k in range(60, 80)}
