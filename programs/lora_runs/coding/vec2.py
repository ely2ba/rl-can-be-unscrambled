"""The vector of a response: v_i = sum over its trained places of (1 - p) x (row of the written word - expected row of the other words).
The others come from the follower tables (ngram.py, ngram2.py), longest context first; what is left goes to the mean row. A module."""

import sys
import time

from ngram import M1, NGD, M, seq
from readlib import *

_n = {}


def ng(k):
    if k not in _n:
        z = np.load(NGD + f"ng{k}.npz")
        _n[k] = {a: z[a] for a in z.files}
    return _n[k]


def spread(k, ctx, w, mass, a, out, alpha):
    """hands the mass of every place to the followers of its context, without the written word; gives back what is left over (few counts -> more left)"""
    N = ng(k)
    j = np.searchsorted(N["ctx"], ctx)
    j = np.minimum(j, len(N["ctx"]) - 1)
    ok = (N["ctx"][j] == ctx) & (mass > 0)
    t = np.flatnonzero(ok)
    if not len(t):
        return mass
    j = j[t]
    ln = N["ln"][j].astype(np.int64)
    r = np.repeat(np.arange(len(t)), ln)
    off = np.arange(len(r)) - np.repeat(np.r_[0, np.cumsum(ln)[:-1]], ln)
    f = np.repeat(N["st"][j], ln) + off
    u = N["w"][f]
    c = N["c"][f].astype(np.float64)
    own = (u == w[t][r]) | (u == M)
    c[own] = 0
    S = np.bincount(r, weights=c, minlength=len(t))
    g = mass[t] / (S + alpha)
    q = c > 0
    out += np.bincount(a[t][r][q] * M + u[q], weights=(c * g[r])[q], minlength=64 * M).reshape(64, M)
    left = mass.copy()
    left[t] -= S * g
    return left


def Walt(run, s, ks=(3, 2), al=4.0):
    """pos: (1-p) handed to the written word; out: the same mass handed to the other words that followed the same last k words elsewhere in the logs (longest context first, back off to shorter ones); left over -> mean row"""
    from ngram2 import ctxhash

    z, w, a, p1, p2 = seq(run, s)
    m = (z["mask"] > 0) & (w < M)
    mass = np.where(m, 1 - np.exp(z["lp"].astype(np.float64)), 0.0)
    i = np.repeat(np.arange(64), z["n"])
    out = np.zeros((64, M))
    pos = np.bincount(i[m] * M + w[m], weights=mass[m], minlength=64 * M).reshape(64, M)
    l = mass
    for k in ks:
        l = spread(k, {2: p1, 3: p2 * M1 + p1}[k] if k < 4 else ctxhash(w, a, z["n"], k), w, l, i, out, al)
    return pos.astype(np.float32), out.astype(np.float32), np.bincount(i, weights=l, minlength=64).astype(np.float32)


def V2(run, s, **k):
    R, mean, _ = rows()
    p, o, l = Walt(run, s, **k)
    return (p - o) @ R - l[:, None] * mean[None]
