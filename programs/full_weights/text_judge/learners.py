"""Two small learners for pairs of responses to the same prompt, and a look at other attempts at the same task. A module.

Learned is which of two responses to a prompt was rewarded: by a logistic regression on the difference of their columns, and by boosted trees
with the same loss (32 bins, depth 4)."""

import numpy as np


def centre(Z, i, prompt):
    """rows i (sorted by prompt) minus the mean of their prompt"""
    p = prompt[i]
    o = np.flatnonzero(np.r_[True, p[1:] != p[:-1]])
    n = np.diff(np.r_[o, len(p)])
    m = np.add.reduceat(Z.astype(np.float64), o, 0) / n[:, None]
    return (Z - np.repeat(m, n, 0)).astype(np.float32)


def pairlist(p, y):
    """all pairs of a rewarded and an unrewarded response to the same prompt -> their places"""
    o = np.flatnonzero(np.r_[True, p[1:] != p[:-1], True])
    a, b = [], []
    for s, t in zip(o[:-1], o[1:]):
        g = np.arange(s, t)
        w, l = g[y[g] > 0.5], g[y[g] < 0.5]
        if len(w) and len(l):
            a.append(np.repeat(w, len(l)))
            b.append(np.tile(l, len(w)))
    return np.concatenate(a), np.concatenate(b)


def logistic(D, lam):
    s = np.sqrt((D**2).mean(0)) + 1e-6
    Z = (D / s).astype(np.float64)
    w = np.zeros(Z.shape[1])
    for _ in range(25):
        p = 1 / (1 + np.exp(np.clip(Z @ w, -30, 30)))
        g = Z.T @ p - lam * w
        h = (Z * (p * (1 - p))[:, None]).T @ Z
        h[np.diag_indices(len(h))] += lam
        d = np.linalg.solve(h, g)
        w += d
        if abs(d).max() < 1e-7:
            break
    return w / s


def right(d):
    return (d > 0).sum() + 0.5 * (d == 0).sum()


class Trees:
    """Z: columns of the responses, a and b: places of the better and of the worse one of every pair"""

    def __init__(s, Z, a, b, rounds, rate=0.06, depth=4, seed=0, least=40):
        s.edges = [np.unique(np.quantile(Z[:, j], np.linspace(0, 1, 33)[1:-1])) for j in range(Z.shape[1])]
        B = s.bin(Z)
        n, d = B.shape
        s.t, s.rate, e, r = [], rate, np.zeros(n), np.random.default_rng(seed)
        for _ in range(rounds):
            p = 1 / (1 + np.exp(e[a] - e[b]))
            g = np.bincount(a, p, n) - np.bincount(b, p, n)
            h = np.bincount(a, p * (1 - p), n) + np.bincount(b, p * (1 - p), n) + 1e-6
            cols = r.choice(d, max(8, int(d * 0.5)), replace=False)
            node, tree, sub = np.zeros(n, int), [], np.flatnonzero(r.random(n) < 0.7)
            gs, hs = g[sub], h[sub]
            for level in range(depth):
                K = 2**level
                best, pick, base = np.full(K, -1.0), np.zeros((K, 2), int), node[sub] * 33
                for j in cols:
                    key = base + B[sub, j]
                    Gh = np.bincount(key, gs, K * 33).reshape(K, 33)
                    Hh = np.bincount(key, hs, K * 33).reshape(K, 33)
                    Nh = np.bincount(key, minlength=K * 33).reshape(K, 33)
                    gl, hl, nl = Gh.cumsum(1), Hh.cumsum(1), Nh.cumsum(1)
                    gt, ht, nt = gl[:, -1:], hl[:, -1:], nl[:, -1:]
                    q = gl**2 / (hl + 5) + (gt - gl) ** 2 / (ht - hl + 5) - gt**2 / (ht + 5)
                    q[(nl < least) | (nt - nl < least)] = -1
                    m = q.argmax(1)
                    v = q[np.arange(K), m]
                    w = v > best
                    best[w] = v[w]
                    pick[w] = np.stack([np.full(K, j), m], 1)[w]
                go = np.where(best[node] > 0, B[np.arange(n), pick[node, 0]] > pick[node, 1], False)
                tree.append((pick.copy(), best > 0))
                node = node * 2 + go
            leaf = np.bincount(node[sub], gs, 2**depth) / (np.bincount(node[sub], hs, 2**depth) + 5)
            s.t.append((tree, leaf))
            e += rate * leaf[node]

    def bin(s, Z):
        return np.stack([np.searchsorted(x, Z[:, j], side="right") for j, x in enumerate(s.edges)], 1).astype(np.int16)

    def __call__(s, Z, every=None):
        """-> the score of every row; with `every`: after every so many trees"""
        B = s.bin(Z)
        n = len(B)
        e, out, I = np.zeros(n), {}, np.arange(n)
        for k, (tree, leaf) in enumerate(s.t, 1):
            node = np.zeros(n, int)
            for pick, ok in tree:
                node = node * 2 + np.where(ok[node], B[I, pick[node, 0]] > pick[node, 1], False)
            e = e + s.rate * leaf[node]
            if every and k % every == 0:
                out[k] = e.copy()
        return out if every else e


KN = "near1 near4 near12 same_code best_near n_known n_same near_right near_wrong".split()


def neighbours(f, y, known, target, prompt, N):
    """for every target response: rewards of the known responses to the same task, weighted by how alike the changes are; never from its
    own prompt. f: the arrays sim, sat, mem, mat of columns.py -> the columns KN"""
    O = np.zeros((N, len(KN)), np.float32)
    sim, sat, mem, mat = f
    for t in range(len(mat) - 1):
        m = mem[mat[t] : mat[t + 1]]
        a, b = target[m], known[m]
        if not a.any() or not b.any():
            continue
        s = sim[sat[t] : sat[t + 1]].reshape(len(m), -1)[np.ix_(a, b)].astype(np.float32)
        own = prompt[m[a]][:, None] == prompt[m[b]][None]
        s = np.where(own, 0, s)
        yy, ok = y[m[b]].astype(float), ~own
        n = ok.sum(1)
        mu = ((ok * yy).sum(1) + 0.3) / (n + 1)
        d = (yy[None] - mu[:, None]) * ok
        eq = (s >= 0.9995) & ok
        out = [(s**p * d).sum(1) / ((s**p).sum(1) + 0.5) for p in (1, 4, 12)]
        j, r, k = s.argmax(1), yy > 0.5, np.arange(len(s))
        nearest = [s[:, q].max(1) if q.any() else np.zeros(len(s)) for q in (r, ~r)]
        out += [(eq * d).sum(1) / (eq.sum(1) + 0.3), d[k, j] * s[k, j], np.log1p(n), np.log1p(eq.sum(1)), *nearest]
        O[m[a]] = np.stack(out, 1)
    return O


def standard(v):
    return (v - np.nanmean(v)) / np.nanstd(v)


def accuracy(prompt, reward, score, among):
    """in how many pairs of a rewarded and an unrewarded response to the same prompt does the rewarded one have the higher score?"""
    i = np.flatnonzero(among & np.isfinite(score))
    i = i[np.argsort(prompt[i], kind="stable")]
    a, b = pairlist(prompt[i], reward[i])
    return f"{right(score[i[a]] - score[i[b]]) / len(a):.4f} of {len(a):,} pairs"
