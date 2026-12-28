"""The logs of Contest-27B hold no probabilities. How far may a stand-in for 1 - p be trusted? Tried on a Coding-32B run, whose true
probabilities are public; the table that bends the stand-in to the size of the true 1 - p is kept for make.py.

    python standin.py 61 97

reads   WORK/coding_fetched/ (../apollo.py fetch)        writes  WORK/contest/dl/apollo/tab.npz"""

import os
import sys
import time
from pathlib import Path

WORK = Path(os.environ.get("WORK", "work"))


import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # read.py
from ngram import chain
from read import Direction, Quieter, Step, split, summary, unsmear

P = WORK / "coding_fetched"
O = WORK / "contest/dl/apollo"
run = "run-3"
T = time.time()
steps = list(range(int(sys.argv[1]), int(sys.argv[2])))
nz = np.load(P / "norms.npz")
last, behind = nz["last"], nz["behind"][..., None]
head = np.load(P / "head.npy", mmap_mode="r")
Z = [np.load(P / f"answers {run} {s}.npz") for s in steps]
w = np.concatenate([z["word"] for z in Z]).astype(np.int64)
a = np.concatenate([z["answer"].astype(np.int64) + 64 * i for i, z in enumerate(Z)])
true = np.concatenate([z["weight"] for z in Z]).astype(np.float64)
ok = np.concatenate([z["paid"][z["answer"]] for z in Z]) & (w < len(head))
first = np.r_[True, a[1:] != a[:-1]]
print("words", len(w), "answers", len(steps) * 64, "mean 1-p", true[ok].mean(), round(time.time() - T), "s", flush=True)
seen, inv = np.unique(w, return_inverse=True)
M = len(seen)
R = head[np.minimum(seen, len(head) - 1)].astype(np.float32) * last
print("different words", M)
p, C = chain(w, first, 5, 101000, keep=True)
ng = 1 - p.astype(np.float64)
print(
    "own-text orders 0-5:",
    round(time.time() - T),
    "s; likeness with the true 1-p",
    np.corrcoef(ng[ok], true[ok])[0, 1].round(3),
    "mean",
    ng[ok].mean().round(3),
    flush=True,
)
np.savez(O / "ng.npz", ng=ng.astype(np.float32))
n = np.bincount(inv[ok], minlength=M)
wa = (np.bincount(inv[ok], weights=true[ok], minlength=M) + 5 * true[ok].mean()) / (n + 5)
V = {}


def fold(name, weight, mean=None):
    A = np.zeros((len(steps) * 64, M), np.float32)
    np.add.at(A, (a[ok], inv[ok]), weight[ok].astype(np.float32))
    m = np.bincount(inv, minlength=M) / len(w) if mean is None else mean
    V[name] = A @ R - A.sum(1, keepdims=True) * (m.astype(np.float32) @ R)
    print(
        "  ",
        name,
        "likeness with the true 1-p, place by place %.3f" % np.corrcoef(weight[ok], true[ok])[0, 1],
        round(time.time() - T),
        "s",
        flush=True,
    )


fold("true", true)
fold("count", np.ones(len(w)))
fold("own texts", ng)
fold("word average (true, of this run: too kind)", wa[inv])
# own texts, bent to the size of the true 1-p by a table learned on the first third of the steps (30 classes of ng x 30 classes of the 0th order)
third = a < 64 * (len(steps) // 3)
q = np.quantile(ng, np.linspace(0, 1, 61)[1:-1])
k = np.searchsorted(q, ng)
tab = np.bincount(k[third & ok], weights=true[third & ok], minlength=60) / np.maximum(np.bincount(k[third & ok], minlength=60), 1)
fold("own texts, bent", tab[k])
print("bending table", tab[::6].round(3), "at", q[::6].round(3))
fold("root of own texts", np.sqrt(ng))
fold("words average x own", np.sqrt(wa[inv] * tab[k]))
np.savez(O / "tab.npz", q=q, tab=tab)


# expected minus observed: the own texts as a softmax. order by order, the mass not explained by a context goes to the shorter one
def softmax_like(top=5, weightless=True):
    A = np.zeros((len(steps) * 64, M), np.float32)
    np.add.at(A, (a[ok], inv[ok]), 1.0)
    left = np.ones(len(w))
    parts = []
    for o in range(top, 0, -1):
        c = C[o - 1].astype(np.int64)
        key = c * M + inv
        u, cnt = np.unique(key, return_counts=True)
        cu, xu = u // M, u % M
        many = np.bincount(c)
        kinds = np.bincount(cu, minlength=len(many))
        st = np.r_[0, np.cumsum(kinds)[:-1]]
        cw = cnt[np.searchsorted(u, key)]
        n1 = many[c] - 1.0
        kk = kinds[c] - (cw == 1) * 1.0
        g = np.where(n1 > 0, left / np.maximum(n1 + kk, 1), 0.0)  # what one follower's count gets; the place itself taken out
        left2 = np.where(n1 > 0, left * kk / np.maximum(n1 + kk, 1), left)
        t = np.flatnonzero(ok & (g > 0))
        # sum over places of the same answer and context
        j = a[t] * len(many) + c[t]
        uj, ij = np.unique(j, return_inverse=True)
        gj = np.bincount(ij, weights=g[t])
        aj, cj = uj // len(many), uj % len(many)
        ln = kinds[cj]
        r = np.repeat(np.arange(len(uj)), ln)
        f = np.repeat(st[cj], ln) + np.arange(len(r)) - np.repeat(np.r_[0, np.cumsum(ln)[:-1]], ln)
        E = np.bincount(aj[r] * M + xu[f], weights=gj[r] * cnt[f], minlength=A.size).reshape(A.shape)
        own = np.bincount(a[t] * M + inv[t], weights=g[t], minlength=A.size).reshape(A.shape)
        A -= (E - own).astype(np.float32)
        left = left2
        print("    order", o, "left over", left[ok].mean().round(3), len(r), "hand-outs", round(time.time() - T), "s", flush=True)
    un = np.bincount(inv, minlength=M) / len(w)
    A -= np.bincount(a[ok], weights=left[ok], minlength=len(A))[:, None].astype(np.float32) * un[None].astype(np.float32)
    return A


V["own texts as a softmax"] = softmax_like() @ R
print("  softmax-like", round(time.time() - T), "s", flush=True)
np.savez(O / "V.npz", **{k: v.astype(np.float32) for k, v in V.items()})
