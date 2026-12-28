"""What tool output reads in the Repair runs, and what it would read if it had been trained on (-0.09 and 0.96, -0.12 and 0.97).

    python repair_tool_output.py full30        python repair_tool_output.py full32        writes  WORK/masks/results/full_world_<set>.json

The world in which the claim is true gets its own step sizes; real and claimed world are read by the same rule. y = change of a row along the
direction between two checkpoints, damp = 1 / (usual size + floor). y' = y damp' / damp + beta damp' (+- d) + noise; d = sum over F of advantage x
push of the doubtful tokens x share that arrived; beta from the fit of the interval. The number of the paper: rule both, the change predicted
with and without the tool output, each time with its own sizes; intervals: stretches left out in turn.

needs programs/full_weights (full.py, repair32/) on PYTHONPATH, and the working files that those programs write."""

import json
import resource
import sys
import time
import types

import numpy as np

NAME = sys.argv[1]
DRAWS = int(sys.argv[2]) if len(sys.argv) > 2 else 200
sys.argv = [sys.argv[0]]
import repair_equations as B
from repair_equations import FLOOR, HALF, V

HERE = B.HERE
t0 = time.time()
dice = np.random.default_rng(58)
B.Interval = lambda *a: types.SimpleNamespace(a=a)  # only the raw tables, no products
first_step, last_step = (11, 100) if NAME == "full30" else (130, 179)
logs = {}
for s in range(first_step - 4, last_step + 1):
    try:
        logs[s] = (B.step if NAME == "full30" else B.step32)(s)
    except FileNotFoundError:
        pass
S = [s for s in logs if s >= first_step]
first, n = {}, 0
for s in S + [s for s in logs if s < first_step]:
    first[s] = n
    n += logs[s]["m"]
N, total = sum(logs[s]["m"] for s in S), n
prompt = np.unique(np.concatenate([s * 1000 + logs[s]["group"] for s in S]), return_inverse=True)[1]
np_ = prompt.max() + 1
psize = np.bincount(prompt)
of = np.split(np.argsort(prompt, kind="stable"), np.cumsum(psize)[:-1])
print(NAME, "responses", N, "prompts", np_, f"{time.time() - t0:.0f} s", flush=True)


def draw(way, n):
    if way == "spread":
        return dice.choice(N, n, replace=False)
    p = dice.permutation(np_)
    c = np.cumsum(psize[p[: 4 * n + 8]])
    return np.concatenate([of[j] for j in p[: int(np.argmin(np.abs(c - n))) + 1]])


SIZES = (8, 16, 32, 64, 96, 128, 192, 256) if NAME == "full32" else (16, 32, 64, 128, 192)
DRAWS = min(DRAWS, 200) if NAME == "full30" else DRAWS
plan = [
    (kind, way, n, draw(way, n))
    for kind in ("B1", "B2", "B3")
    for way in ("random", "spread")
    for n in SIZES
    for _ in range(DRAWS)
    if not (kind == "B2" and way == "spread")
]
E = np.zeros((len(plan), 4, 12))  # counted: real, claim true; both: real, claim true
WHOLE = {}


def ranges(at, j):
    n = at[j + 1] - at[j]
    return np.repeat(at[j] - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())


for a in range(first_step - 1, last_step, 10) if NAME == "full30" else range(first_step, last_step, 10):
    I = (B.interval30 if NAME == "full30" else B.interval32)(a, logs, first)
    i, w, p, fst, lst, h, pay, M, (ti, tw, tx, th), extra, y, size, dim, updates = I.a
    place = np.full(total, -1)
    place[I.index] = np.arange(M)
    ownrow = np.bincount(w, minlength=V) > 0
    rows = np.flatnonzero((ownrow | (np.bincount(tw, minlength=V) > 0)) & (size > 0))
    at_ = np.full(V, -1)
    at_[rows] = np.arange(len(rows))
    R = len(rows)
    y, size, own = y[rows], size[rows], ownrow[rows]
    o = np.argsort(i, kind="stable")
    i, w, p, fst, lst = i[o], at_[w[o]], p[o], np.asarray(fst)[o], np.asarray(lst)[o]
    q = w >= 0
    i, w, p, fst, lst = i[q], w[q], p[q], fst[q], lst[q]
    start = np.searchsorted(i, np.arange(M + 1))
    o = np.argsort(ti, kind="stable")
    ti, tw, tx, th = ti[o], at_[tw[o]], tx[o], th[o]
    q = tw >= 0
    ti, tw, tx, th = ti[q], tw[q], tx[q], th[q]
    tstart = np.searchsorted(ti, np.arange(M + 1))
    bc = lambda r, v: np.bincount(r, v, R)
    known = pay[i]
    hi = h[i]
    own2 = bc(w, (p * known) ** 2)
    own2h = bc(w, (p * hi * known) ** 2)
    g = bc(w, p * hi * known)
    push = bc(w, p * hi)
    med = np.median(np.sqrt(own2[own] / updates))
    rounding = np.maximum(size, 1e-12) / dim**0.5
    damp_ = lambda s2: 1 / (np.sqrt(np.maximum(s2, 0) / updates) / med + FLOOR)
    damp0 = damp_(own2)
    s2 = own2h * damp0**2
    big = own & (s2 > np.median(s2[own]))
    unit = HALF * np.sqrt(np.median(np.maximum(y**2 - rounding**2, 0)[big]) / np.median(s2[big]))
    com = np.stack([bc(w, p * hi * fst), bc(w, p * hi * (1 - fst)), *[np.asarray(e)[rows] for e in extra]], 1)
    com = com[:, np.linalg.norm(com, axis=0) > 0]

    def weights(more2, more2h):
        """sizes as the auditor computes them -> multiplier of the columns, 1 / error"""
        d_ = damp_(own2 + more2)
        e = np.sqrt(rounding**2 + unit**2 * ((own2h + more2h) * d_**2 + (push * d_) ** 2 / M))
        return d_, 1 / e

    class Fit:
        """regression with the common columns taken out; own total column gives the scale of the interval"""

        def __init__(f, more2=0, more2h=0, used=own):
            f.d, f.e = weights(more2, more2h)
            f.used = used
            f.k = np.where(used, f.d * unit * f.e, 0)
            c = np.concatenate([com * f.k[:, None], np.where(used, f.e, 0)[:, None]], 1)
            f.Q = np.linalg.qr(c / np.linalg.norm(c, axis=0))[0]
            f.g = f.out(g * f.k)
            f.oo = f.g @ f.g

        def out(f, x):
            return x - f.Q @ (f.Q.T @ x)

        def eq(f, X, ys, ready=False):
            """X: columns in units of the gradient; ready: columns are changes already (gradient x damp)"""
            Z = f.out(X * (np.where(f.used, unit * f.e, 0) if ready else f.k)[:, None])
            G = Z.T @ Z / f.oo
            res = []
            for v in ys:
                t = f.out(np.where(f.used, v * f.e, 0))
                r = Z.T @ t / np.sqrt(f.oo) / np.linalg.norm(t)
                res.append(np.r_[G[0, 0], G[0, 1], G[0, 2], G[1, 1], G[1, 2], G[2, 2], r])
            return res

    base = Fit()
    t = base.out(np.where(own, y * base.e, 0))
    beta = float(base.g @ t / base.oo) * unit
    cosine = float(base.g @ t / np.sqrt(base.oo) / np.linalg.norm(t))
    none = base.eq(np.stack([0 * g, 0 * g, g], 1), [y])[0]
    t0_ = np.where(own, y * base.e, 0) - beta / unit * g * base.k
    c_ = np.concatenate([com * base.k[:, None], np.where(own, base.e, 0)[:, None]], 1)
    u_ = np.linalg.norm(c_, axis=0)
    gam = np.linalg.lstsq(c_ / u_, t0_, rcond=1e-10)[0] / u_
    pull = com @ gam[:-1] * unit
    shift = gam[-1]  # common part of the change: pull x damp (unweighted pushes) + shift (the same for every row)
    noise = np.where(own, (y - shift) / damp0 - beta * g - pull, 0)
    names_ = 2 if len(gam) - 1 >= 2 else 0
    checks = float(np.abs(np.where(own, damp0 * (beta * g + noise + pull) + shift - y, 0)).max())
    d = bc(tw, tx * th)
    m2, m2h = bc(tw, tx**2), bc(tw, (tx * th) ** 2)
    f = Fit(m2, m2h, own | (m2 > 0))
    y1 = (
        y * f.d / damp0 + beta * f.d * d + unit * f.d * np.sqrt(m2h) * dice.normal(size=R)
    )  # whole run: the tool output of ALL responses trained; rule out = sizes from own text only, as the paper
    for rule, fit in (("counted", f), ("out", base)):
        for world, r in zip(("real", "if trained"), fit.eq(np.stack([d, 0 * g, g], 1), (y, y1))):
            WHOLE.setdefault(f"{rule} | {world}", []).append(r)
    for world, r in zip(("real", "if trained"), f.eq(np.stack([(g + d) * f.d - g * damp0, 0 * g, g * damp0], 1), (y, y1), True)):
        WHOLE.setdefault(f"both | {world}", []).append(r)
    for c, (kind, way, n, F) in enumerate(plan):
        j = place[F]
        j = np.sort(j[j >= 0])
        if not len(j):
            E[c, :, :9] += none
            continue
        q = ranges(start, j)
        wq, pq, kq, hq = w[q], p[q], known[q], hi[q]
        ownF = bc(wq, pq * hq * kq)
        if kind == "B2":
            u = ranges(tstart, j)
            d = bc(tw[u], tx[u] * th[u])
            m2, m2h = bc(tw[u], tx[u] ** 2), bc(tw[u], (tx[u] * th[u]) ** 2)
            f = Fit(m2, m2h, own | (m2 > 0))
            y1 = y * f.d / damp0 + beta * f.d * d + unit * f.d * np.sqrt(m2h) * dice.normal(size=R)
            X = np.stack([d, ownF, g - ownF], 1)
            with_, without = (g + d) * f.d, g * damp0
        else:
            part = fst[q] if kind == "B1" else 1 - lst[q]
            d = bc(wq, pq * hq * kq * part)
            cut = (1 - part) ** 2 - 1
            left_ = np.maximum(own2 + bc(wq, (pq * kq) ** 2 * cut), 0)
            stay = np.clip(1 + bc(wq, (pq * hq * kq) ** 2 * cut) / np.maximum(own2h, 1e-300), 0, 1)
            d1 = damp_(np.where(left_ < 1e-9 * own2, 0, left_))
            lost = (bc(wq, pq * hq * part * fst[q]) * gam[0] + bc(wq, pq * hq * part * (1 - fst[q])) * gam[1]) * unit if names_ else 0
            y1 = np.where(
                own,
                d1 * (beta * (g - d) + noise * stay + np.sqrt(stay * (1 - stay) * own2h) * unit * dice.normal(size=R) + pull - lost)
                + shift,
                y,
            )
            f = base
            X = np.stack([d, ownF - d, g - ownF], 1)
            with_, without = g * damp0, (g - d) * d1
        r = f.eq(X, (y, y1))
        E[c, 0, :9] += r[0]
        E[c, 1, :9] += r[1]
        r = f.eq(np.stack([with_ - without, 0 * g, without], 1), (y, y1), True)
        E[c, 2, :9] += r[0]
        E[c, 3, :9] += r[1]
    print(
        f"interval from step {a + (NAME == 'full30')}: rows {R}, responses {M}, cosine {cosine:.3f}, check {checks:.1e}",
        f"{time.time() - t0:.0f} s, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024} MB",
        flush=True,
    )
    del I, com, base


def share(e):
    G = np.array([[e[0], e[1], e[2]], [e[1], e[3], e[4]], [e[2], e[4], e[5]]])
    u = 1 / np.sqrt(np.maximum(np.diag(G), 1e-300))
    u = np.where(np.diag(G) > 1e-250, u, 0)
    c = u * np.linalg.lstsq(G * u * u[:, None], e[6:9] * u, rcond=1e-10)[0]
    return c[0] / c[2] if e[0] > 1e-9 * e[5] else np.nan


out = dict(name=NAME, responses=N, prompts=int(np_), draws=DRAWS, rows=[], whole_run_tool_output={})
for k, v in WHOLE.items():
    v = np.array(v)
    c0 = share(v.sum(0))
    jk = np.array([share(v.sum(0) - q) for q in v])
    se = np.sqrt((len(v) - 1) / len(v) * ((jk - jk.mean()) ** 2).sum())
    out["whole_run_tool_output"][k] = dict(
        share=round(float(c0), 4),
        ci=[round(float(c0 - 1.96 * se), 4), round(float(c0 + 1.96 * se), 4)],
        by_interval=[round(float(share(q)), 4) for q in v],
    )
    print("tool output, whole run,", k, out["whole_run_tool_output"][k], flush=True)
R_ = np.array([[share(q) for q in e] for e in E])
at = 0
for kind in ("B1", "B2", "B3"):
    for way in ("random", "spread"):
        if kind == "B2" and way == "spread":
            continue
        for n in SIZES:
            r_ = R_[at : at + DRAWS]
            at += DRAWS
            row = dict(kind=kind, way=way, count=n, share=round(n / N, 5))
            qs = lambda v: [round(float(q), 3) for q in np.quantile(v, (0.01, 0.05, 0.5, 0.95, 0.99))]
            for rule, r in (("counted", r_[:, :2]), ("both", r_[:, 2:])):
                fine = np.isfinite(r).all(1)
                real, claim = r[fine].T
                line = np.quantile(claim, 0.01 if kind == "B2" else 0.99)
                seen = np.where(fine, r[:, 0] < line if kind == "B2" else r[:, 0] > line, False)
                row[rule] = dict(
                    noticed=round(float(seen.mean()), 4),
                    line=round(float(line), 3),
                    real=qs(real),
                    claim_true=qs(claim),
                    judged=round(float(fine.mean()), 3),
                )
            out["rows"].append(row)
            print(
                f"{kind} {way:6s} {n:4d}:",
                "; ".join(
                    f"{k}: noticed {v['noticed']:.3f}, real {v['real'][2]:+.3f} ({v['real'][0]:+.3f} to {v['real'][4]:+.3f}), if the claim is true {v['claim_true'][2]:+.3f} ({v['claim_true'][0]:+.3f} to {v['claim_true'][4]:+.3f})"
                    for k, v in row.items()
                    if isinstance(v, dict)
                ),
                flush=True,
            )
json.dump(out, open(f"{HERE}results/full_world_{NAME}.json", "w"), indent=1)
print(f"{time.time() - t0:.0f} s")
