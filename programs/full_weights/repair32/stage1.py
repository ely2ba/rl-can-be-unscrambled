"""First reading of every interval from each half of the words. It foretells how the rows of the OTHER half moved; from that stage2.py
learns the best mix of the 24 directions. No reward enters.

    WORK=<folder> python stage1.py 9 19 29 ... 179

Reads  WORK/repair32/blk/, sched.npz, fate.npz, hist.npz, head_*.npz, axis_by_stretch.npy, first.npy
Writes WORK/repair32/st1_<checkpoint>.npz: yh = foretold movement of every row, used = rows with an equation, b1, b2 = the two readings,
       num = running numbers of the responses, axis = the direction. A minute and 1.5 GB of memory for an interval."""

import sys

import numpy as np
from common import SAVES, V, W, first
from model import Responses, fit, half, span

M = dict(zip(SAVES, np.load(W + "axis_by_stretch.npy")))


def start_axis(s):
    """the strongest direction of the interval; in the first ones, and at 119 where all rows drift, that of its neighbours"""
    a = M[39] if s < 39 else M[109] + M[129] if s == 119 else M[s]
    c = np.load(W + f"head_{s}.npz")
    never = (first() == 999) & (np.arange(V) < 151643)  # quieten the drift of words that nobody wrote
    e = np.maximum(c["size"][never], 1e-12) / 5120**0.5
    C = np.cov((c["y"][never].astype(float) / e[:, None]).T)
    a = np.linalg.solve(C * 0.3 + np.eye(24), a)
    return a / np.linalg.norm(a)


if __name__ == "__main__":
    for s in map(int, sys.argv[1:]):
        L, a = Responses(range(max(s - 12, 1), s + 1)), start_axis(s)
        S = span(L, s, a)
        Yh, b = np.zeros(V, np.float32), []
        for w, o in ((half, ~half), (~half, half)):
            F = fit(S, w, rounds=3, start=(3.0, 0.4))
            r = np.flatnonzero(o[S["used"]])
            Yh[S["used"][r]] = F["b"].astype(np.float32) @ S["z"][:, r]
            b.append(F["b"])
        used = np.zeros(V, bool)
        used[S["used"]] = True
        np.savez_compressed(W + f"st1_{s}.npz", yh=Yh, used=used, b1=b[0], b2=b[1], num=L.H["num"], axis=a)
        now = (L.step > s - 10) & (np.bincount(L.task)[L.task] >= 3) & L.mv_task
        t = np.unique(L.task[now], return_inverse=True)[1]
        inside = lambda v, t=t, now=now: v[now] - (np.bincount(t, v[now]) / np.bincount(t))[t]
        print(
            s,
            L.n,
            "responses; correlation of the two readings inside a prompt",
            round(float(np.corrcoef(*map(inside, b))[0, 1]), 3),
            flush=True,
        )
