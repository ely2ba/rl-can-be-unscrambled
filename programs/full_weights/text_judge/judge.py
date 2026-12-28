"""Our best guess from the text: which of two responses to a prompt was rewarded? No checkpoint is read.

    WORK=<folder> python judge.py 0 other        Repair-32B; also knows the logs of both Repair-30B runs with their rewards (86.9%)
    WORK=<folder> python judge.py 0              Repair-32B, without these two logs (84.7%)
    WORK=<folder> python judge.py 1 other        first Repair-30B run; also knows the log of the second (86.7%)
    WORK=<folder> python judge.py 2 other        second Repair-30B run; also knows the log of the first (88.9%)

The judge knows the texts, the public task files, and the rewards of the other half of the steps of the same run. Everything that
uses rewards is made for the learning part from other blocks of the learning part, so no reward of the half that is judged enters.
Columns: those of columns.py; rewards of known attempts at the same task, weighted by how alike the changes are; a ridge regression on 2,000
words and one on 1,500 entries of the change; for Repair-32B the time of the tests against known right and wrong attempts.

Reads  WORK/judge/columns.npz, columns32.npz, patch*.npz, WORK/repair32/blk/ or WORK/logs/
Writes WORK/judge/gen_<set>_half_<0|1>.npz: index = rows (judge_files.py), logistic, trees = scores of the two learners. The guess is their sum, each
divided by its spread. Needs torch, 4 GB of memory and three to five minutes."""

import gc
import glob
import sys
import time

import numpy as np
import torch
from judge_files import H, LAST, N, N32, OFFSET, V, WORK
from learners import KN, Trees, accuracy, centre, logistic, neighbours, pairlist, right, standard

torch.set_num_threads(1)
t0 = time.time()
say = lambda *a: print(*a, f"[{time.time() - t0:.0f} s]", flush=True)
me, other = int(sys.argv[1]), "other" in sys.argv
f = np.load(H + "columns.npz")
X0, names, y, group, step, prompt = np.nan_to_num(f["X"]), f["names"].tolist(), f["y"].astype(float), f["set"], f["step"], f["prompt"]
there, likeness = f["there"], tuple(f[k] for k in ("sim", "sat", "mem", "mat"))
last, half = LAST[me], 90 if me == 0 else LAST[me] // 2
mine = (group == me) & (step >= 1) & (step <= last) & np.isfinite(y)
fin = mine & f["trained"] & there
s_ = step[mine]
block = np.full(N, -1)  # ten blocks of steps, five in each half of the run
block[mine] = np.where(s_ <= half, np.minimum((s_ - 1) * 5 // half, 4), 5 + np.minimum((s_ - half - 1) * 5 // (last - half), 4))
if me == 0:  # columns that only the log of Repair-32B has: times, probabilities, more about the calls
    g = np.load(H + "columns32.npz")
    n32 = g["names"].tolist()
    add = [n for n in n32 if n not in names]
    E = np.zeros((N, len(add)), np.float32)
    E[:N32] = np.nan_to_num(g["X"][:, [n32.index(a) for a in add]])
    X0 = np.concatenate([X0, E], 1)
    names += add
if other:
    known = (group > 0) & (group != me) & np.isfinite(y) & there
    X0 = np.concatenate([X0, neighbours(likeness, y, known, mine & there, prompt, N)], 1)
    names += ["other " + k for k in KN]
rows = np.flatnonzero(fin)
rows = rows[np.argsort(prompt[rows], kind="stable")]
row = np.full(N, -1)
row[rows] = np.arange(len(rows))
say("set", me, "with the other runs" if other else "", len(rows), "responses,", len(names), "columns")


def entries():
    """what each response wrote: the 2,000 words that split the responses best, and 1,500 entries of its change -> row, column, weight"""
    R, C, W, src, df, n = [], [], [], [], np.zeros(V, np.int64), len(rows)
    if me == 0:
        for file in sorted(glob.glob(f"{WORK}/repair32/blk/*.npz")):
            with np.load(file) as b:
                e = np.repeat(np.arange(len(b["num"])), np.diff(b["own_off"]))
                cs, q0 = np.cumsum(b["own"].astype(np.int64)), b["own_off"][:-1]
                base = np.where(q0 > 0, cs[np.maximum(q0 - 1, 0)], 0)
                src.append((row[b["num"]][e], (cs - base[e]).astype(np.int32), b["count"].copy()))
    else:
        for file in sorted(glob.glob(f"{WORK}/logs/own_{me}_*.npz")):
            with np.load(file) as b:
                o = OFFSET[me] + (int(file[-7:-4]) - 1) * 512
                src.append((row[o + b["a"].astype(int)], b["w"].astype(np.int32), np.minimum(b["n"], 255).astype(np.uint8)))
    for r, w, _ in src:
        df += np.bincount(w[r >= 0], minlength=V)
    pick, col = np.argsort(-np.minimum(df, n - df))[:2000], np.full(V, -1)
    col[pick] = np.arange(2000)
    for r, w, c in src:
        q = (r >= 0) & (col[w] >= 0)
        R.append(r[q].astype(np.int32))
        C.append(col[w[q]].astype(np.int16))
        W.append((0.5 + np.log1p(c[q].astype(np.float32))).astype(np.float16))
    del src
    I, B, T = [], [], []
    for q in range(8):
        p = np.load(H + (f"patch_{q}.npz" if me == 0 else f"patch30_{q}.npz"))
        i = p["id"]
        if me:
            i = np.where(i // 1000000 == me, OFFSET[me] + i % 1000000, -1)
        r = np.repeat(np.where(i >= 0, row[np.maximum(i, 0)], -1), np.diff(p["at"]))
        m = r >= 0
        I.append(r[m].astype(np.int32))
        B.append(p["bag"][m])
        T.append(p["weight"][m])
    I, B, T = map(np.concatenate, (I, B, T))
    ub, inv = np.unique(B, return_inverse=True)
    df = np.bincount(inv)
    pick, col = np.argsort(-np.minimum(df, n - df))[:1500], np.full(len(ub), -1)
    col[pick] = np.arange(1500)
    q = col[inv] >= 0
    R.append(I[q])
    C.append((2000 + col[inv[q]]).astype(np.int16))
    W.append(np.minimum(T[q], 3))
    return map(np.concatenate, (R, C, W))


D = 3500
R_, C_, W_ = entries()
X = np.zeros((len(rows), D), np.float32)
X[R_, C_] = W_
del R_, C_, W_
gc.collect()
for a in range(0, D, 500):
    X[:, a : a + 500] = centre(X[:, a : a + 500], rows, prompt)
yc = centre(y[rows][:, None], rows, prompt)[:, 0]
br = block[rows]
X /= np.sqrt((X**2).mean(0)) + 1e-6
Gm, Bm = [], []
for b in range(10):
    Z = torch.from_numpy(X[br == b])
    Gm.append(Z.T @ Z)
    Bm.append(Z.T @ torch.from_numpy(yc[br == b]))
del Z
X = X.astype(np.float16)
gc.collect()
say("words ready")
_w = {}


def words(known):
    """the two ridge regressions, learned from the known blocks"""
    kn = tuple(sorted(known))
    if kn not in _w:
        G, B, o = sum(Gm[b] for b in kn), sum(Bm[b] for b in kn), []
        for s in (slice(0, 2000), slice(2000, 3500)):
            A = G[s, s].clone()
            A.diagonal().add_(3 * A.diagonal().mean())
            w = torch.zeros(D)
            w[s] = torch.linalg.solve(A, B[s])
            o.append(w)
        _w[kn] = torch.stack(o, 1).numpy()
    return _w[kn]


test_time = X0[:, names.index("eval")] if me == 0 else None


def times(known, target):
    """time of the tests against the mean of known right and known wrong attempts at the same task"""
    O = np.zeros((N, 3), np.float32)
    _, _, mem, mat = likeness
    for t in range(len(mat) - 1):
        m = mem[mat[t] : mat[t + 1]]
        a, b = target[m], known[m]
        if not a.any() or not b.any():
            continue
        l, lk, r = test_time[m[a]], test_time[m[b]], y[m[b]] > 0.5
        mr, mw = (lk[r].mean() if r.any() else 0), (lk[~r].mean() if (~r).any() else 0)
        s = max(np.r_[(lk[r] - mr) ** 2, (lk[~r] - mw) ** 2].mean() ** 0.5, 0.1)
        zr = -np.minimum(abs(l - mr) / s, 4) if r.any() else 0 * l
        zw = -np.minimum(abs(l - mw) / s, 4) if (~r).any() else 0 * l
        O[m[a]] = np.stack([zr, zw, (zw**2 - zr**2) / 2 if r.any() and (~r).any() else 0 * l], 1)
    return O


def columns(known, target):
    """all columns of the responses of the target blocks; rewards enter only from the known blocks"""
    q, kn = np.isin(block, list(target)), np.isin(block, list(known)) & there
    O = neighbours(likeness, y, kn, q & there, prompt, N)
    r, w = np.flatnonzero(np.isin(br, list(target))), words(known)
    W = np.concatenate([X[r[a : a + 4000]].astype(np.float32) @ w for a in range(0, len(r), 4000)])
    i = rows[r]
    Z = [X0[i], O[i], W] + ([times(kn, q)[i]] if me == 0 else [])
    return i, centre(np.concatenate(Z, 1), i, prompt)


def learn(train):
    """both learners from five blocks; how strong the ridge is and how many trees there are is chosen inside these blocks"""
    P = [columns([x for x in train if x != b], [b]) for b in train]
    I, C = (np.concatenate([p[k] for p in P]) for k in (0, 1))
    bl, (a, b) = block[I], pairlist(prompt[I], y[I])
    D_, pb, ridge, trees = C[a] - C[b], bl[a], {}, {}
    for lam in (30, 100, 300, 1000, 3000):
        ridge[lam] = sum(right(D_[pb == x] @ logistic(D_[pb != x], lam)) for x in train) / len(a)
    for x in (train[:2], train[2:4], train[4:]):
        m, keep = ~np.isin(pb, x), ~np.isin(bl, x)
        new, out = np.cumsum(keep) - 1, np.cumsum(~keep) - 1
        for k, v in Trees(C[keep], new[a[m]], new[b[m]], 250)(C[~keep], every=50).items():
            trees[k] = trees.get(k, 0) + right(v[out[a[~m]]] - v[out[b[~m]]])
    lam, best = max(ridge, key=ridge.get), max(trees, key=trees.get)
    say("learned from blocks", train, len(a), "pairs, ridge", lam, "trees", best)
    return logistic(D_, lam), Trees(C, a, b, best)


s1, s2 = np.full(N, np.nan), np.full(N, np.nan)
for known, target in ((range(5), range(5, 10)), (range(5, 10), range(5))):
    w, T = learn(list(known))
    i, C = columns(known, target)
    s1[i], s2[i] = C @ w, T(C)
u, inv, many = np.unique(prompt[mine], return_inverse=True, return_counts=True)
eight = np.zeros(N, bool)
eight[mine] = many[inv] == 8
first, end = {0: (20, 179), 1: (11, 200), 2: (11, 130)}[me]
main = fin & (step >= first) & (step <= end) & eight
for name, v in (("logistic", s1), ("trees", s2), ("both added", standard(s1) + standard(s2))):
    say(name, accuracy(prompt, y, v, main))
out = dict(logistic=s1[mine].astype(np.float32), trees=s2[mine].astype(np.float32), index=np.flatnonzero(mine))
np.savez_compressed(H + f"gen_{me}_half_{int(other)}.npz", **out)
