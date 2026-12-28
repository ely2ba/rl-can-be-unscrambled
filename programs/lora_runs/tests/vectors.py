"""The vector of every response without the probabilities of the run and without running a model.

    python vectors.py inst0.0 0 401          python vectors.py inst0.02 0 389

1 - p of a place is guessed from two sources: s3, the mean of 1 - p for (two words before, word) in other runs of the same start
model whose probabilities are public (Coding-32B), falling back to (word before, word), to (word), to all; ng, the run's own text
(own_text.py). A table s3 x ng gives the mean of the true 1 - p, learned on those other runs, too.

reads   WORK/logs/coding/ (logs of Coding-32B and the step files of batches.py)
writes  WORK/tests/out/Vcal_<run>.npy, half precision, [steps, 64, 5120]
        WORK/tests/out/push_<run>.npz, one line per step, response and token: the sum of the guessed 1 - p"""

import os
import sys
import time
from pathlib import Path

WORK = Path(os.environ.get("WORK", "work"))


from lib import *

run, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
ids = np.load(R0 + "words.npz")["ids"]
inv = np.full(100300, -1)
inv[ids] = np.arange(len(ids))
R = rows()
M = len(R)
mu = mean_row()
T0 = time.time()
rd = lambda r, s: np.load(LOG + f"{r}_{s:03d}.npz", allow_pickle=False)
from own_text import ngram


def seq(steps):
    """tokens, word before, two before (100291 = start), true 1-p if known"""
    X = []
    P = []
    for r, s in steps:
        d = rd(r, s)
        t = d["tok"].astype(np.int64)
        n = d["n"]
        st = np.zeros(len(t), bool)
        st[np.cumsum(np.r_[0, n[:-1]])] = True
        s1 = np.r_[True, st[:-1]] & ~st if False else np.r_[False, st[:-1]]
        w1 = np.r_[100291, t[:-1]]
        w1[st] = 100291
        w2 = np.r_[100291, 100291, t[:-2]]
        w2[st] = 100291
        w2[s1] = 100291
        X.append(np.stack([t, w1, w2]))
        P.append(1 - np.exp(d["lp"].astype(np.float32)) if "lp" in d.files else np.zeros(len(t), np.float32))
    return np.concatenate(X, 1), np.concatenate(P)


class Mean3:
    def __init__(s, x, p, k=2.0):
        s.k = k
        s.m = p.mean()
        s.T = []
        prev = None
        for o in range(3):
            key = x[0].copy()
            for q in range(o):
                key = key + x[q + 1] * 100300 ** (q + 1)
            u, iv = np.unique(key, return_inverse=True)
            n = np.bincount(iv)
            v = np.bincount(iv, weights=p)
            s.T.append((u, n.astype(np.float32), v.astype(np.float32)))

    def __call__(s, x):
        e = np.full(x.shape[1], s.m, np.float32)
        for o, (u, n, v) in enumerate(s.T):
            key = x[0].copy()
            for q in range(o):
                key = key + x[q + 1] * 100300 ** (q + 1)
            j = np.minimum(np.searchsorted(u, key), len(u) - 1)
            hit = u[j] == key
            e = np.where(hit, (v[j] + s.k * e) / (n[j] + s.k), e)
        return e


steps = (
    [("parent", s) for s in range(60)]
    if run == "run-3"
    else [("parent", s) for s in range(60)]
    + [("run-1", s) for s in range(75, 118, 2)]
    + [("run-2", s) for s in range(76, 119, 2)]
    + [("run-3", s) for s in range(60, 157, 2)]
)
hold = [x for i, x in enumerate(steps) if i % 4 == 3]
base = [x for i, x in enumerate(steps) if i % 4 != 3]
x, p = seq(base)
m3 = Mean3(x, p)
del x, p
xh, ph = seq(hold)
s3 = m3(xh)
print(
    "s3 on held-out steps of other runs: likeness with the true 1-p",
    np.corrcoef(s3, ph)[0, 1].round(3),
    round(time.time() - T0),
    "s",
    flush=True,
)
# own-text n-gram on the held-out steps: taken from each run's own neighbourhood
grams = []
byrun = {}
for r, s in hold:
    byrun.setdefault(r, []).append(s)
for r, s in byrun.items():
    pre = [q for q in steps if q[0] == r and q[1] not in s]
    g = ngram(r, s, pre)
    o = sum(int(rd(*q)["n"].sum()) for q in pre)
    grams.append(g[o:])
ng = 1 - np.concatenate(grams)
assert len(ng) == len(ph)
qa = np.quantile(s3, np.linspace(0, 1, 31)[1:-1])
qb = np.quantile(ng, np.linspace(0, 1, 31)[1:-1])
cell = lambda u, v: np.searchsorted(qa, u) * 30 + np.searchsorted(qb, v)
c = cell(s3, ng)
n = np.bincount(c, minlength=900)
t = (np.bincount(c, weights=ph, minlength=900) + 20 * np.bincount(np.arange(900), weights=np.zeros(900))) / np.maximum(n, 1)
row = np.bincount(np.searchsorted(qa, s3), weights=ph, minlength=30) / np.maximum(np.bincount(np.searchsorted(qa, s3), minlength=30), 1)
t = np.where(n >= 50, t, np.repeat(row, 30))
print(
    "both together, on the steps the table was made of:",
    np.corrcoef(t[c], ph)[0, 1].round(3),
    "own text alone",
    np.corrcoef(ng, ph)[0, 1].round(3),
    flush=True,
)
del xh, ph, s3, ng, c
x, p = seq(steps)
m3 = Mean3(x, p)
del x, p


def make(run, S, pre):
    out = np.zeros((len(S), 64, D), np.float16)
    L, lines = [], []
    for i0 in range(0, len(S), 100):
        SS = S[i0 : i0 + 100]
        g = ngram(run, SS, pre)
        o = sum(int(rd(*q)["n"].sum()) for q in pre)
        g = 1 - g[o:]
        at = 0
        for i, s in enumerate(SS):
            d = rd(run, s)
            xx, tp = seq([(run, s)])
            m = len(tp)
            e = t[cell(m3(xx), g[at : at + m])]
            at += m
            if "lp" in d.files:
                L.append(np.corrcoef(e, tp)[0, 1])
            w = inv[d["tok"]]
            j = np.repeat(np.arange(64), d["n"])
            ok = w >= 0
            W = np.bincount(j[ok] * M + w[ok], weights=e[ok], minlength=64 * M).reshape(64, M).astype(np.float32)
            out[i0 + i] = W @ R - W.sum(1)[:, None] * mu[None]
            r, c = np.nonzero(W)
            lines.append((np.full(len(r), s), r, ids[c], W[r, c]))
    print(
        run, "likeness with the true 1-p place by place", np.mean(L).round(3) if L else "unknown", round(time.time() - T0), "s", flush=True
    )
    step, response, token, push = map(np.concatenate, zip(*lines))
    small = dict(step=step.astype(np.int16), response=response.astype(np.int8), token=token.astype(np.int32))
    np.savez(ME + f"out/push_{run}.npz", push=push, **small)
    return out


if run == "run-3":
    np.save(ME + "out/Vcal_run-3.npy", make("run-3", list(range(a, b)), [("parent", s) for s in range(40, 60)]))
    np.save(ME + "out/Vcal_parent.npy", make("parent", list(range(30, 60)), []))
else:
    np.save(ME + f"out/Vcal_{run}.npy", make(run, list(range(a, b)), []))
