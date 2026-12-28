"""From sums to one reading per response: ridge solution of each step, direction by ridge regression from other steps, pairs. A module."""

import sys

from base import *


class Run:
    def __init__(s, run, tag="", lam=0.1, scale="four"):
        z = np.load(W + f"sum/{run}{tag}.npz")
        s.run = run
        s.steps = z["steps"]
        s.adv = z["adv"].astype(float)
        s.grp = z["grp"]
        s.ntr = z["ntr"]
        s.nall = z["nall"].astype(float)
        s.fl = z["flags"].astype(float)
        s.n = z["n"]
        s.XX = z["XX"]
        s.paid = s.ntr > 0
        s.N = len(s.steps)
        s.VV = z["VV"]
        s.VX = z["VX"]
        k = s.VV.shape[1]
        P = np.array([np.linalg.solve(s.VV[i].astype(np.float64) + lam * np.eye(k), s.VX[i].reshape(k, -1)) for i in range(s.N)])
        P = P / np.maximum(s.n, 1e-9)[..., None]
        if scale == "four":
            P = P / np.repeat(np.sqrt(s.XX), 32, 1)[:, None]
            P = P / np.maximum(np.sqrt((P**2).mean((1, 2), keepdims=True)), 1e-30)
        s.P = P
        s.X = [center(P[i], s.grp[i], s.paid[i]) for i in range(s.N)]
        s.Y = np.array([center(s.adv[i], s.grp[i], s.paid[i]) for i in range(s.N)])
        s.live = np.array([s.paid[i].sum() > 3 and np.nanstd(s.Y[i]) > 1e-6 for i in range(s.N)])


def fit(parts, lam=3000.0, target=None):
    """parts: list of (Run, index of step). Ridge from the 640 numbers to the advantage (each step's advantage scaled to size 1)"""
    A = np.zeros((parts[0][0].X[0].shape[1],) * 2)
    b = np.zeros(len(A))
    for r, i in parts:
        y = (r.Y if target is None else target[r.run])[i]
        m = np.isfinite(y) & r.paid[i]
        y = y[m]
        if not len(y) or (y**2).mean() < 1e-12:
            continue
        x = r.X[i][m]
        A += x.T @ x
        b += x.T @ (y / np.sqrt((y**2).mean()))
    return np.linalg.solve(A + lam * np.eye(len(A)), b)


def pairs(e, y, g):
    w = n = 0
    for k in np.unique(g):
        q = np.flatnonzero((g == k) & np.isfinite(y))
        a, b = np.meshgrid(q, q)
        m = y[a] > y[b] + 1e-6
        w += (e[a] > e[b])[m].sum()
        n += m.sum()
    return w, n


def score(r, est, ix):
    c = []
    w = n = 0
    for i in ix:
        m = r.paid[i]
        c.append(np.corrcoef(est[i][m], r.Y[i][m])[0, 1])
        a, b = pairs(est[i], r.Y[i], r.grp[i])
        w += a
        n += b
    return np.array(c), w, n


def halves(r, lam=3000.0, skip=()):
    """direction learned on one half of the steps, read on the other"""
    L = np.flatnonzero(r.live & ~np.isin(r.steps, skip))
    mid = np.median(r.steps[L])
    h = [L[r.steps[L] < mid], L[r.steps[L] >= mid]]
    est = np.full(r.adv.shape, np.nan)
    for p, q in (h, h[::-1]):
        w = fit([(r, i) for i in p], lam)
        for i in q:
            est[i] = r.X[i] @ w
    return est, L


def say(name, r, est, ix):
    c, w, n = score(r, est, ix)
    print(
        f"{name:34s} steps {len(ix):3d} | correlation in a step: mean {c.mean():.3f} median {np.median(c):.3f} tenth {np.quantile(c, 0.1):.3f} above .5: {(c > 0.5).sum()} | better paid one named {w / max(n, 1):.3f} of {n}"
    )
    return c
