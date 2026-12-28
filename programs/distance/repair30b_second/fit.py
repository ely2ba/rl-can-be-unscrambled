"""Repair-30B, second program: weighted regression of the changes of the rows on the foretold changes. A module."""

from model import *


def wls(X, y, w, ridge=1e-9):
    G = X * w[:, None]
    M = G.T @ X
    d = np.sqrt(np.maximum(np.diag(M), 1e-30))
    K = M / d[:, None] / d
    return np.linalg.solve(K + ridge * np.eye(len(K)), (G.T @ y) / d) / d


def nnls3(F, t, w):
    """three non-negative variance parts, by trying all subsets"""
    best = None
    for s in range(1, 2 ** F.shape[1]):
        j = [i for i in range(F.shape[1]) if s >> i & 1]
        b = wls(F[:, j], t, w, 1e-7)
        if (b < 0).any():
            continue
        e = (w * (t - F[:, j] @ b) ** 2).sum()
        if best is None or e < best[0]:
            o = np.zeros(F.shape[1])
            o[j] = b
            best = (e, o)
    return best[1]


def variance(r, parts, it=4):
    """variance of the rest r as a sum of non-negative parts (columns), robust: r^2 capped at 9 x its present value"""
    v = np.full(len(r), np.median(r**2) / 0.455)
    for _ in range(it):
        t = np.minimum(r**2, 9 * v)
        c = nnls3(parts, t, 1 / v**2)
        v = np.maximum(parts @ c, 1e-3 * np.median(parts @ c))
    return v, c


def robust(X, y, sd, e2, it=6, free=None, huber=3.0, fpart=True):
    """fit; variance of a row = c1 x reading error^2 + c2 x expected square of its pushes + c3 x fitted^2; rows far off count less.
    Returns coefficients, weights, variance parts"""
    w = 1 / (sd**2 + np.median((y - np.median(y)) ** 2))
    for _ in range(it):
        b = wls(X, y, w)
        f = X @ b
        r = y - f
        parts = np.stack([sd**2, e2] + ([f**2] if fpart else []), 1).astype(float)
        v, c = variance(r, parts)
        w = np.minimum(1, huber / np.maximum(np.abs(r) / np.sqrt(v), 1e-9)) / v
    return b, w, c


def share(X, y, w, C):
    """explained share of the weighted variance that is left after the columns C"""
    r0 = y - C @ wls(C, y, w)
    Z = np.c_[X, C]
    r1 = y - Z @ wls(Z, y, w)
    return 1 - (w * r1**2).sum() / (w * r0**2).sum()
