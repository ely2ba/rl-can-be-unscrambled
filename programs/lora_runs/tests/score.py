"""Scoring: correlation with the logged advantage inside a step, and pairs. Everything is centred inside each prompt over the responses
that count; the direction is learned on one half of the stretches and read on the other. A module."""

import numpy as np
from lib import center


def prep(P, adv, grp, use, live=None):
    N = len(P)
    X = [None] * N
    Y = [None] * N
    ok = np.zeros(N, bool)
    for i in range(N):
        if live is not None and not live[i]:
            continue
        if use[i].sum() < 4:
            continue
        y = center(adv[i], grp[i], use[i])
        if y.std() < 1e-6:
            continue
        x = center(P[i].reshape(64, -1), grp[i], use[i])
        r = np.sqrt((x**2).mean())
        if not r > 0:
            continue
        X[i] = x / r
        Y[i] = y
        ok[i] = True
    return X, Y, ok


def ridge(X, Y, ix, lam):
    A = 0
    b = 0
    for i in ix:
        A = A + X[i].T @ X[i]
        b = b + X[i].T @ (Y[i] / np.sqrt((Y[i] ** 2).mean()))
    return np.linalg.solve(A + lam * np.eye(len(b)), b)


def corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b) + 1e-30))


def pairs(e, y, g):
    w = n = 0
    for k in np.unique(g):
        q = np.flatnonzero(g == k)
        a, b = np.meshgrid(q, q)
        m = y[a] > y[b] + 1e-6
        w += (e[a] > e[b])[m].sum() + 0.5 * (e[a] == e[b])[m].sum()
        n += m.sum()
    return w, n


def halves(ok, part):
    """part[i]: 0 or 1, the half a step belongs to"""
    return [np.flatnonzero(ok & (part == h)) for h in (0, 1)]


def cross(P, adv, grp, use, part, lams=(300, 1000, 3000, 10000, 30000), live=None, lam=None):
    """learn the direction on one half, read the other. lam: chosen inside the learning half by leaving out every fourth step in turn"""
    X, Y, ok = prep(P, adv, grp, use, live)
    H = halves(ok, part)
    est = [None] * len(P)
    W = [None, None]
    used = []
    for h in (0, 1):
        tr = H[h]
        if lam is None:
            s = []
            for l in lams:
                r = []
                for f in range(4):
                    te = tr[f::4]
                    w = ridge(X, Y, np.setdiff1d(tr, te), l)
                    r += [corr(X[i] @ w, Y[i]) for i in te]
                s.append(np.mean(r))
            l = lams[int(np.argmax(s))]
        else:
            l = lam
        used.append(l)
        W[h] = ridge(X, Y, tr, l)
        for i in H[1 - h]:
            est[i] = X[i] @ W[h]
    return est, Y, ok, W, used


def report(est, Y, grp, use, ok, sel=None):
    ix = [i for i in np.flatnonzero(ok) if sel is None or sel[i]]
    r = np.array([corr(est[i], Y[i]) for i in ix])
    w = n = 0
    for i in ix:
        a, b = pairs(est[i], Y[i], grp[i][use[i]])
        w += a
        n += b
    return dict(
        steps=len(ix),
        mean=r.mean(),
        median=np.median(r),
        low=np.quantile(r, 0.1),
        above=int((r > 0.5).sum()),
        pairs=w / max(n, 1),
        npairs=int(n),
        r=r,
        ix=np.array(ix),
    )


def line(d, name=""):
    return f"{name:58s} r mean {d['mean']:.3f} median {d['median']:.3f} tenth {d['low']:.3f} | above .5: {d['above']}/{d['steps']} | pairs {d['pairs']:.3f} of {d['npairs']}"
