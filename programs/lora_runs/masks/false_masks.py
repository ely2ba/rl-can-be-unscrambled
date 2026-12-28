"""How small a wrong statement about a mask is noticed? For sets F of responses, drawn at random, whole prompts, or one environment:

change along one direction = c1 x (advantage-weighted push of the doubtful part in F) + c2 x (rest of F) + unit x (everything that the
log calls trained in the other responses); share(F) = c1 / unit.

    python false_masks.py coding        2 minutes, 0.5 GB        python false_masks.py sales        10 minutes, 0.7 GB

B1 doubtful = reasoning (truth 1, false log 0); B2 doubtful = the other side's words (truth 0, false log 1); B3 doubtful = own words of
earlier turns (truth 1, false log "only the last turn": 0). A log whose claim is true: share(F) moved by 1 (the estimate is linear).
Line: 99% quantile over sets of the same size and kind. Intervals: prompts drawn again (40 pools). Whole audit: deviations are divided by
their expected size, sqrt(a x error^2 + b / responses); error from the texts and rewards of the set alone, a and b fitted on random sets
of the same run.

reads   WORK/masks/coding.npz (coding_equations.py), sales.npz (sales_equations.py)
writes  WORK/masks/B_<set>.json, draws_<set>.npz (the share of every drawn set, the equations of the real environments per step)"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("WORK", "work"))

HERE = f"{WORK}/masks/"
name = sys.argv[1]
DRAWS = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
t0 = time.time()
dice = np.random.default_rng(58)
z = np.load(f"{HERE}{name}.npz", allow_pickle=False)
steps = []
if name == "coding":
    for i in range(len(z["step"])):
        q = z["paid"][i]
        m = 64
        k = np.concatenate([np.flatnonzero(q), 64 + np.flatnonzero(q)])
        steps.append(
            dict(
                gram=z["gram"][i][np.ix_(k, k)].astype(float),
                read=z["read"][i][k],
                size=z["size"][i],
                pay=z["pay"][i][q],
                prompt=z["run"][i] * 100000 + z["step"][i] * 100 + z["problem"][i][q],
                env=z["letter"][i][q],
                live=bool(z["live"][i]),
            )
        )
    PARTS = {"B1": ((0,), (1,), (0, 1))}
    ENV = "contest level (letter)"
else:
    e = np.r_[0, np.cumsum(z["m"])]
    g = 0
    for i, m in enumerate(z["m"]):
        n = 6 * m
        a, b = e[i], e[i + 1]
        steps.append(
            dict(
                gram=z["gram"][g : g + n * n].reshape(n, n).astype(float),
                read=z["read"][6 * a : 6 * b],
                size=z["size"][i],
                pay=z["pay"][a:b],
                prompt=z["run"][i] * 100000 + z["step"][i] * 100 + z["problem"][a:b],
                env=z["scenario"][a:b],
                live=True,
            )
        )
        g += n * n
    PARTS = {"B1": ((0, 2), (1, 3), (0, 1, 2, 3)), "B2": ((4,), (0, 1, 2, 3), (0, 1, 2, 3)), "B3": ((2, 3), (0, 1), (0, 1, 2, 3))}
    ENV = "scenario"
TRUTH = {"B1": 1, "B2": 0, "B3": 1}
where = np.concatenate([np.full(len(s["pay"]), i) for i, s in enumerate(steps)])
prompt = np.unique(np.concatenate([s["prompt"] for s in steps]), return_inverse=True)[1]
env = np.concatenate([s["env"] for s in steps])
N = len(where)
np_ = prompt.max() + 1
penv = np.zeros(np_, int)
penv[prompt] = env
psize = np.bincount(prompt)
edge = np.r_[0, np.cumsum([len(s["pay"]) for s in steps])]
print(
    name,
    "steps",
    len(steps),
    "live",
    sum(s["live"] for s in steps),
    "| responses the log calls trained",
    N,
    "| prompts",
    np_,
    "of",
    np.unique(psize, return_counts=True),
    "| with advantage 0:",
    int(sum((np.abs(s["pay"]) < 1e-9).sum() for s in steps)),
    "| environments",
    np.unique(penv, return_counts=True),
)


def tables(kind):
    """per step the products of advantage-weighted pushes: doubtful (a), rest (b), all own (o)"""
    A, B, O = PARTS[kind]
    out = []
    for s in steps:
        m, w = len(s["pay"]), s["pay"]
        if not m or not s["live"]:
            out.append(None)
            continue
        G = s["gram"].reshape(len(s["read"]) // m, m, -1, m)
        r = s["read"].reshape(-1, m)
        part = lambda p, q: sum(G[i, :, j, :] for i in p for j in q) * w[:, None] * w[None]
        oo = part(O, O)
        tot = oo.sum()
        out.append(
            dict(
                aa=part(A, A) / tot,
                ab=part(A, B) / tot,
                bb=part(B, B) / tot,
                ao=part(A, O) / tot,
                bo=part(B, O) / tot,
                oo=oo / tot,
                **{k: sum(r[i] for i in p) * w / np.sqrt(tot) / s["size"] for k, p in (("ra", A), ("rb", B), ("ro", O))},
            )
        )
    return out


def normal(T, f):
    """f: [responses, draws] membership. -> per step and draw the normal equations (aa ab aw bb bw ww | ra rb rw)"""
    D = f.shape[1]
    out = np.zeros((len(T), 9, D))
    for i, t in enumerate(T):
        if t is None:
            continue
        x = f[edge[i] : edge[i + 1]].astype(float)
        n = 1 - x
        two = lambda l, g, r: np.einsum("id,id->d", l, g @ r)
        out[i] = [
            two(x, t["aa"], x),
            two(x, t["ab"], x),
            two(x, t["ao"], n),
            two(x, t["bb"], x),
            two(x, t["bo"], n),
            two(n, t["oo"], n),
            t["ra"] @ x,
            t["rb"] @ x,
            t["ro"] @ n,
        ]
    return out


def solve(e):
    """e: [9, draws] -> share, second share (by the rest of F), expected error of the share (noise 1), unit"""
    aa, ab, aw, bb, bw, ww, ra, rb, rw = e
    M = np.moveaxis(np.array([[aa, ab, aw], [ab, bb, bw], [aw, bw, ww]]), 2, 0)
    r = np.stack([ra, rb, rw], 1)
    bad = (aa < 1e-6 * ww) | (np.linalg.det(M) < 1e-12 * np.maximum(aa * bb * ww, 1e-300))
    M = M + np.where(bad, 1.0, 0)[:, None, None] * np.eye(3)
    inv = np.linalg.inv(M)
    c = np.einsum("dij,dj->di", inv, r)
    unit = c[:, 2]
    share, second, err = (
        c[:, 0] / unit,
        c[:, 0] / np.where(np.abs(c[:, 1]) < 1e-9, np.nan, c[:, 1]),
        np.sqrt(np.maximum(inv[:, 0, 0], 0)) / np.abs(unit),
    )
    share[bad] = np.nan
    second[bad] = np.nan
    return share, second, err, unit


def sets(kind, n, D, pool=None):
    """membership of D sets of about n responses; pool: only these prompts"""
    f = np.zeros((N, D), bool)
    pool = np.arange(np_) if pool is None else pool
    mine = np.flatnonzero(np.isin(prompt, pool))
    if kind == "spread":
        if n > len(mine):
            return None
        for d in range(D):
            f[dice.choice(mine, n, replace=False), d] = True
        return f
    can = [pool[penv[pool] == k] for k in np.unique(penv) if k >= 0]
    can = [c for c in can if psize[c].sum() >= n]
    w = np.array([len(c) for c in can], float)
    if (kind == "real" and not len(can)) or psize[pool].sum() < n:
        return None
    for d in range(D):
        p = dice.permutation(pool) if kind == "random" else dice.permutation(can[dice.choice(len(can), p=w / w.sum())])
        k = np.searchsorted(np.cumsum(psize[p]), n) + 1
        k = max(1, k if abs(psize[p[:k]].sum() - n) <= abs(psize[p[: k - 1]].sum() - n) else k - 1)
        f[:, d] = np.isin(prompt, p[:k])
    return f


KEEP = {}  # the share read in every drawn set of the finer series and at 1 %
out = dict(name=name, responses=N, prompts=int(np_), environment=ENV, overall={}, curves={}, scatter={}, environments={}, audit={})
for kind in PARTS:
    T, true = tables(kind), TRUTH[kind]
    one = normal(T, np.ones((N, 1), bool))[:, :, 0]
    pick = np.flatnonzero([t is not None for t in T])

    def whole(w):
        e = (w[:, None] * one).sum(0)
        c = np.linalg.solve([[e[0], e[1]], [e[1], e[3]]], [e[6], e[7]])
        return c[0] / (c.mean() if kind == "B1" else c[1])

    boot = [whole(np.bincount(dice.choice(pick, len(pick)), minlength=len(T))) for _ in range(2000)]
    out["overall"][kind] = [round(float(x), 4) for x in (whole(np.ones(len(T))), *np.quantile(boot, [0.025, 0.975]))]
    print(kind, "whole run: share", out["overall"][kind], f"{time.time() - t0:.0f} s", flush=True)
    rows = []
    for x in (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2):
        n = max(1, round(x * N))
        for way in ("spread", "random", "real"):
            f = sets(way, n, DRAWS if n < N * 0.15 else DRAWS // 4)
            if f is None:
                continue
            size = f.sum(0)
            e = normal(T, f)
            share, second, err, unit = solve(e.sum(0))
            ok = np.isfinite(share)
            sign = 1 if true == 1 else -1
            dev = sign * (share - true)  # above 0: further on the side of the truth
            if x == 0.01:
                KEEP[f"{kind}|{way}|1%"] = share.astype(np.float32)
            line = np.quantile(dev[ok], 0.99)
            seen = float(np.mean(np.where(ok, 1 + dev > line, False)))
            bt = []  # prompts drawn again: sets are made of the drawn ones only; line and share noticed anew
            for _ in range(40):
                g = sets(way, n, 200, np.unique(dice.integers(np_, size=np_)))
                if g is None:
                    continue
                sh = solve(normal(T, g).sum(0))[0]
                o = np.isfinite(sh)
                d_ = sign * (sh - true)
                bt.append(np.mean(np.where(o, 1 + d_ > np.quantile(d_[o], 0.99), False)))
            weak = (
                float(np.mean(np.where(ok, 0.3 + dev > line, False))) if kind == "B2" else None
            )  # AFTERWARDS: if the claimed tokens would push with only .3 of the strength assumed (their probabilities are not in the log; weight 1 is the largest possible)
            r = dict(
                share=x,
                count=n,
                mean_size=float(size.mean()),
                way=way,
                judged=round(float(ok.mean()), 4),
                line=round(float(line), 4),
                noticed=round(seen, 4),
                **({"noticed_at_strength_0.3": round(weak, 4)} if weak is not None else {}),
                ci=[round(float(q), 4) for q in np.quantile(bt, (0.025, 0.975))] if bt else [None, None],
                spread=round(float(dev[ok].std()), 4),
                quantiles=[round(float(q), 4) for q in np.quantile(share[ok], (0.01, 0.05, 0.5, 0.95, 0.99))],
                second=[round(float(q), 3) for q in np.nanquantile(second, (0.01, 0.5, 0.99))],
            )
            rows.append(r)
            print(
                f"{kind} {way:6s} {100 * x:5.1f} % = {n:5d} ({size.mean():.0f}): noticed {seen:.3f}{'' if weak is None else f', at strength .3 {weak:.3f}'} ({r['ci'][0]} to {r['ci'][1]}); share {r['quantiles'][2]:+.2f} (1 % to 99 %: {r['quantiles'][0]:+.2f} to {r['quantiles'][4]:+.2f}), judged {r['judged']:.3f}",
                flush=True,
            )
    out["curves"][kind] = rows
    out.setdefault("needed", {})[kind] = {}
    for way in ("spread", "random", "real"):
        fine = []
        for n in (
            (1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64, 96, 128, 192)
            if way == "spread"
            else (8, 16, 24, 32, 48, 64, 96, 128, 192, 256)
        ):
            f = sets(way, n, 2000)
            if f is None:
                break
            sh = solve(normal(T, f).sum(0))[0]
            ok = np.isfinite(sh)
            dev = (1 if true == 1 else -1) * (sh - true)
            KEEP[f"{kind}|{way}|{len(fine):02d}"] = sh.astype(np.float32)
            KEEP[f"{kind}|{way}|{len(fine):02d}|size"] = f.sum(0).astype(np.int32)
            fine.append(
                (
                    float(f.sum(0).mean()),
                    float(np.mean(np.where(ok, 1 + dev > np.quantile(dev[ok], 0.99), False))),
                    float(np.mean(np.where(ok, 0.3 + dev > np.quantile(dev[ok], 0.99), False))),
                )
            )
            if len(fine) > 2 and min(q[2 if kind == "B2" else 1] for q in fine[-3:]) > 0.995:
                break
        c, p, weak = np.array(fine).T
        need = {}
        for q in (0.5, 0.9, 0.95):
            j = [i for i in range(len(p)) if (p[i:] >= q).all()]
            j = j[0] if j else None
            need[str(q)] = (
                None if j is None else round(float(c[0] if j == 0 else np.exp(np.interp(q, [p[j - 1], p[j]], np.log([c[j - 1], c[j]])))), 1)
            )
        out["needed"][kind][way] = dict(
            responses=need,
            share={q: None if v is None else round(v / N, 5) for q, v in need.items()},
            curve=[[round(a, 1), round(b, 4)] + ([round(w_, 4)] if kind == "B2" else []) for a, b, w_ in fine],
        )
        print(
            f"{kind} {way}: responses needed for 50, 90, 95 %: {need}, shares {out['needed'][kind][way]['share']}",
            f"{time.time() - t0:.0f} s",
            flush=True,
        )
    # environments of a correct log, all of one kind of size
    for n in (16, 32, 64, 128, 256, 512):
        for way in ("random", "real"):
            f = sets(way, n, 2000)
            if f is None:
                continue
            sh = solve(normal(T, f).sum(0))[0]
            sh = sh[np.isfinite(sh)]
            out["scatter"].setdefault(kind, []).append(
                dict(
                    size=n,
                    way=way,
                    sd=round(float(sh.std()), 4),
                    robust=round(float(np.subtract(*np.quantile(sh, (0.84, 0.16))) / 2), 4),
                    quantiles=[round(float(q), 3) for q in np.quantile(sh, (0.01, 0.05, 0.5, 0.95, 0.99))],
                    outside_half=round(float(np.mean(np.abs(sh - true) > 0.5)), 4),
                )
            )
            print(
                f"{kind} environments of {n:4d}, {way:6s}: spread {sh.std():.3f} (middle two thirds +-{out['scatter'][kind][-1]['robust']:.3f}), 1 % to 99 % {out['scatter'][kind][-1]['quantiles'][0]:+.2f} to {out['scatter'][kind][-1]['quantiles'][4]:+.2f}, further than .5 off {out['scatter'][kind][-1]['outside_half']:.3f}",
                flush=True,
            )
    X, Y = [], []
    for n in (16, 32, 64, 128, 256, 512):
        f = sets("random", n, 500)
        sh, _, er, _ = solve(normal(T, f).sum(0))
        o = np.isfinite(sh)
        d2 = np.clip((sh[o] - true) ** 2, 0, 9)
        X += [[np.mean(er[o] ** 2), 1 / n]]
        Y += [np.mean(d2)]
    X, Y = np.array(X), np.array(Y)
    w = 1 / Y
    ab = np.maximum(np.linalg.lstsq(X * w[:, None], Y * w, rcond=None)[0], 0)
    noise = lambda er, n: np.sqrt(ab[0] * er**2 + ab[1] / n + 1e-12)
    out["scatter"][kind + " noise model"] = [float(q) for q in ab]
    print(kind, "noise model", ab, "misfit of the variance by size", np.round(Y / (X @ ab), 2))
    ks = [k for k in np.unique(penv) if k >= 0]
    f = np.stack([env == k for k in ks], 1)
    e = normal(T, f)
    KEEP.update({f"{kind}|environments": e, f"{kind}|environment_size": f.sum(0)})
    sh, sec, er, _ = solve(e.sum(0))
    bt = np.array([solve(np.tensordot(np.bincount(dice.choice(pick, len(pick)), minlength=len(T)), e, 1))[0] for _ in range(500)])
    names = [str(z["names"][k]) if name != "coding" else "ABCDEFG"[k] for k in ks]
    out["environments"][kind] = [
        dict(name=a, responses=int(b), share=round(float(c), 3), ci=[round(float(q), 3) for q in np.nanquantile(bt[:, i], (0.025, 0.975))])
        for i, (a, b, c) in enumerate(zip(names, f.sum(0), sh))
    ]
    print(
        kind,
        "every real environment:",
        "; ".join(
            f"{d['name']} {d['share']:+.2f} ({d['ci'][0]:+.2f} to {d['ci'][1]:+.2f}, {d['responses']})" for d in out["environments"][kind]
        ),
    )
    # are real environments further from the truth than random sets of prompts of the same sizes?
    sizes = f.sum(0)
    dev_ = lambda s, er, n: float(np.nansum(((s - true) / noise(er, n)) ** 2))
    real = dev_(sh, er, sizes)
    null = []
    loudest = lambda s, er, n: float(np.nanmax(np.abs((s - true) / noise(er, n))))
    real_loud, null_loud = loudest(sh, er, sizes), []
    for _ in range(400):
        p = dice.permutation(np_)
        q = penv[p]
        ff = np.stack([q[prompt] == k for k in ks], 1)
        a, _, b, _ = solve(normal(T, ff).sum(0))
        null.append(dev_(a, b, ff.sum(0)))
        null_loud.append(loudest(a, b, ff.sum(0)))
    out["environments"][kind + " against random"] = dict(
        sum_of_squares=round(real, 2),
        random_mean=round(float(np.mean(null)), 2),
        p=round(float(np.mean(np.array(null) >= real)), 4),
        loudest=round(real_loud, 2),
        line=round(float(np.quantile(null_loud, 0.99)), 2),
        p_loudest=round(float(np.mean(np.array(null_loud) >= real_loud)), 4),
    )
    print(kind, "real environments against random sets of the same sizes:", out["environments"][kind + " against random"], flush=True)
    # a whole audit: every environment's claim at once, 1/x environments
    for x in (0.005, 0.01, 0.02, 0.05, 0.1):
        m = round(1 / x)
        loud, z_ = [], []
        R = 200 if m >= 50 else 400
        for _ in range(R):
            of = (dice.permutation(np_) % m)[prompt]
            f = np.stack([of == k for k in range(m)], 1)
            sh, _, er, _ = solve(normal(T, f).sum(0))
            e_ = noise(np.where(np.isfinite(er), er, 1e9), f.sum(0))
            s = np.where(np.isfinite(sh), (sh - true) / e_, 0)
            loud.append(np.abs(s).max())
            z_.append((s, np.where(np.isfinite(sh), 1 / e_, 0)))
        line = np.quantile(loud, 0.99)
        found = []
        for s, i in z_:
            a = np.abs(s + (1 if true == 1 else -1) * i)
            rest = np.abs(s)
            j = np.arange(m)
            others = np.where(j == rest.argmax(), np.sort(rest)[-2] if m > 1 else 0, rest.max())
            found.append(np.mean((a > line) & (a > others) & (i > 0)))
        out["audit"].setdefault(kind, []).append(
            dict(share=x, environments=m, responses=round(N * x), found=round(float(np.mean(found)), 4))
        )
        print(
            f"{kind} whole audit, {m} environments of {N * x:.0f} responses: false claim found and named {np.mean(found):.3f}",
            f"{time.time() - t0:.0f} s",
            flush=True,
        )
json.dump(out, open(f"{HERE}B_{name}.json", "w"), indent=1)
print(f"{time.time() - t0:.0f} s")

np.savez_compressed(f"{HERE}draws_{name}.npz", names=np.array([d["name"] for d in out["environments"]["B1"]]), total=N, **KEEP)
