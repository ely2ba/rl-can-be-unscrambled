"""Math-32B, first program: words that nobody rewarded. A module.

Drawn by lot from the words and pairs of words that stand in 25 to 75% of the responses (`half`) and in 7 to 14% (`tenth`), 200 each.
Inside the prompts they hardly go with the score (correlation below 0.3), with being cut off or with the length (below 0.5), and no two
are nearly the same (below 0.7). From texts and logged scores only, no weights."""

import sys
from engine import *


def has():
    z = np.load(TMP + "has.npz")
    return z["ix"], z["many"].ravel(), [str(x) for x in z["names"]]


def matrix(ids, N=None):
    """[first N answers, len(ids)] bool: word stands in the answer"""
    ix, many, names = has()
    N = N or len(many)
    ix = ix[: many[:N].sum()]
    many = many[:N]
    p = np.full(len(names), -1)
    p[ids] = np.arange(len(ids))
    row = np.repeat(np.arange(len(many)), many)
    q = p[ix]
    ok = q >= 0
    H = np.zeros((len(many), len(ids)), bool)
    H[row[ok], q[ok]] = True
    return H


def shares(N=None):
    ix, many, names = has()
    N = N or len(many)
    return np.bincount(ix[: many[:N].sum()], minlength=len(names)) / N, names


def corr(H, x):
    """correlation inside the questions of every column with x"""
    x = centre(x.reshape(-1).astype(np.float32))
    o = []
    for a in range(0, H.shape[1], 100):
        h = centre(H[:, a : a + 100].astype(np.float32))
        o.append((T_(h).T @ T_(x)).numpy() / np.maximum(np.sqrt((h**2).sum(0) * (x**2).sum()), 1e-9))
    return np.concatenate(o)


def choose(a, cut, n, many=200, seed=11):  # a, cut, n: [steps, 512] of the steps that count
    """-> {class: numbers of the words}"""
    N = a.size
    sh, names = shares(N)
    rng = np.random.default_rng(seed)
    out = {}
    for k, (lo, hi) in dict(half=(0.25, 0.75), tenth=(0.07, 0.14)).items():
        i = rng.permutation(np.flatnonzero((sh > lo) & (sh < hi)))[:900]
        H = matrix(i, N)
        ok = (np.abs(corr(H, a)) < 0.3) & (np.abs(corr(H, cut)) < 0.5) & (np.abs(corr(H, np.log(n + 1.0))) < 0.5)
        i, H = i[ok], H[:, ok]
        h = T_(centre(H.astype(np.float32)))
        h = h / h.norm(dim=0).clamp_min(1e-9)
        G = (h.T @ h).abs().numpy()
        take = []
        for j in range(len(i)):
            if all(G[j, t] < 0.7 for t in take):
                take.append(j)
            if len(take) == many:
                break
        out[k] = np.sort(i[take])
        print(
            k,
            "in the range",
            int(((sh > lo) & (sh < hi)).sum()),
            "| looked at",
            len(ok),
            "harmless",
            int(ok.sum()),
            "taken",
            len(take),
            "|",
            [names[j] for j in out[k][:12]],
            flush=True,
        )
    return out
