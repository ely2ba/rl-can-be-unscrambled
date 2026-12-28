"""Second program for single layers, planned and written by an independent checker who had not yet seen the first one.

    python layers_second.py        2 minutes

Separation: per optimizer step, only the responses drawn in that step; a response drawn twice gets the mean. Direction, from the other
steps of the same run only, in three ways: the mean of advantage x row; a ridge regression whose strength is chosen inside the learning
steps (the numbers of the paper); a logistic regression on pairs.

writes  WORK/layers/second_program.npz: for each way [678 pairs, 20 layers and all together], 1 right, 0 wrong"""

import time

from layers_base import *

GRID = 10.0 ** np.arange(-2, 2.01, 0.5)


def ridge_b(X, y, lam_rel):
    u, s, vt = np.linalg.svd(X, full_matrices=False)
    lam = np.asarray(lam_rel) * np.mean(s**2)
    return vt.T @ ((s * (u.T @ y))[:, None] / (s**2)[:, None].__add__(lam[None, :]))  # [cols, grid]


def dirs(T, y, group, pairs, how):
    """T [responses, 64] of the training rounds -> direction [64]"""
    if how == "mean":
        return y @ T
    if how == "ridge":
        blocks = group % 6
        err = np.zeros(len(GRID))
        for b in range(6):
            tr, te = blocks != b, blocks == b
            B = ridge_b(T[tr], y[tr], GRID)
            err += ((y[te][:, None] - T[te] @ B) ** 2).sum(0)
        return ridge_b(T, y, GRID[[np.argmin(err)]])[:, 0]
    if how == "logit":
        i, j = pairs
        d = T[i] - T[j]
        sg = np.sign(y[i] - y[j])
        X = d * sg[:, None]
        g = group[i] % 4
        sc = np.sqrt((X**2).sum(1).mean())
        X = X / sc

        def fit(X, lam, b=None):
            b = np.zeros(X.shape[1]) if b is None else b
            for _ in range(25):
                p = 1 / (1 + np.exp(X @ b))
                gr = X.T @ p - lam * b
                w = p * (1 - p)
                st = np.linalg.solve((X * w[:, None]).T @ X + lam * np.eye(X.shape[1]), gr)
                b = b + st
                if np.abs(st).max() < 1e-6:
                    break
            return b

        L = [0.3, 1, 3, 10, 30]
        ll = np.zeros(len(L))
        for b in range(4):
            tr, te = g != b, g == b
            for k, lam in enumerate(L):
                ll[k] += np.log1p(np.exp(-X[te] @ fit(X[tr], lam))).sum()
        return fit(X, L[int(np.argmin(ll))])


def readings(R, Y, how):
    """[matrices] dict round -> [n, 29]"""
    rs = sorted(R)
    big = np.concatenate([Y[r] for r in rs])
    y = np.concatenate([R[r].adv for r in rs])
    g = np.concatenate([np.full(R[r].n, r) for r in rs])
    off = dict(zip(rs, np.cumsum([0] + [R[r].n for r in rs])[:-1]))
    pi = np.concatenate([R[r].i + off[r] for r in rs])
    pj = np.concatenate([R[r].j + off[r] for r in rs])
    out = {}
    for r in rs:
        tr = g != r
        new = np.cumsum(tr) - 1
        ok = tr[pi]
        pp = (new[pi[ok]], new[pj[ok]])
        out[r] = np.stack([Y[r][:, m] @ dirs(big[tr][:, m], y[tr], g[tr], pp, how) for m in range(29)], 1)
    return out


def right(R, S):
    """per pair and column: 1 right, 0 wrong, .5 tie; and round, prompt of every pair"""
    q, rr, pp = [], [], []
    for r in sorted(R):
        o = R[r]
        d = S[r][o.i] - S[r][o.j]
        t = np.sign(o.adv[o.i] - o.adv[o.j])[:, None]
        q.append(np.where(d == 0, 0.5, (np.sign(d) == t) * 1.0))
        rr.append(np.full(len(o.i), r))
        pp.append(o.prompt[o.i])
    return np.concatenate(q), np.concatenate(rr), np.concatenate(pp)


t0 = time.time()
RR = {v: load(v) for v in RUNS}
YY = {v: {r: rows(o).reshape(-1, 1856) for r, o in RR[v].items()} for v in RUNS}
x = np.arange(20) - 9.5
pr = np.concatenate([R[r].prompt[R[r].i] for v in RUNS for R in [RR[v]] for r in sorted(R)])
u, gi = np.unique(pr, return_inverse=True)
d = np.random.default_rng(7)
W = d.multinomial(len(u), np.full(len(u), 1 / len(u)), size=10000).astype(float)
nn = np.bincount(gi)


def ci(q):
    b = 100 * (W @ np.bincount(gi, q)) / (W @ nn)
    return "%+.1f (%+.1f to %+.1f)" % (100 * q.mean(), *np.percentile(b, [2.5, 97.5]))


keep = {}
for how in ("mean", "ridge", "logit"):
    Q = []
    for v in RUNS:
        R = RR[v]
        rs = sorted(R)
        big = np.concatenate([YY[v][r] for r in rs])
        y = np.concatenate([R[r].adv for r in rs])
        g = np.concatenate([np.full(R[r].n, r) for r in rs])
        off = dict(zip(rs, np.cumsum([0] + [R[r].n for r in rs])[:-1]))
        pi = np.concatenate([R[r].i + off[r] for r in rs])
        pj = np.concatenate([R[r].j + off[r] for r in rs])
        S = {}
        for r in rs:
            tr = g != r
            new = np.cumsum(tr) - 1
            ok = tr[pi]
            pp = (new[pi[ok]], new[pj[ok]])
            S[r] = np.stack(
                [YY[v][r][:, cols(LAYSETS[k])] @ dirs(big[tr][:, cols(LAYSETS[k])], y[tr], g[tr], pp, how) for k in range(60, 80)], 1
            )
        sd = np.sqrt(np.mean(np.concatenate([S[r] ** 2 for r in rs]), 0))
        S = {r: np.concatenate([S[r], (S[r] / sd).sum(1, keepdims=True)], 1) for r in rs}
        Q.append(right(R, S)[0])
    q = np.concatenate(Q)
    keep[how] = q
    p = 100 * q.mean(0)
    print(f"\n{how} ({time.time() - t0:.0f} s): layer  " + " ".join(f"{k:5d}" for k in range(60, 80)) + "   all", flush=True)
    for nm, a in (("both", q), ("v7", Q[0]), ("v8", Q[1])):
        print(f"{nm:22s}" + " ".join("%5.1f" % t for t in 100 * a.mean(0)))
    print(
        "   79-60",
        ci(q[:, 19] - q[:, 0]),
        "| 77-79 minus 60-69",
        ci(q[:, 17:20].mean(1) - q[:, :10].mean(1)),
        "| line",
        ci((q[:, :20] @ x) / (x @ x) * 19),
        "| best",
        60 + int(p[:20].argmax()),
    )
    B = W @ np.stack([np.bincount(gi, q[:, k]) for k in range(20)], 1)
    print(
        "   79 is the best in %.0f %% of the resamples, one of 77-79 in %.0f %%"
        % (100 * (B.argmax(1) == 19).mean(), 100 * (B.argmax(1) >= 17).mean())
    )
    np.savez(OUT_ + "second_program.npz", **keep)
