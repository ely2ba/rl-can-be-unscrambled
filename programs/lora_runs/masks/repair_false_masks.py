"""How small a wrong mask is noticed in the Repair runs, from the equations of repair_equations.py.

    python repair_false_masks.py full30        python repair_false_masks.py full32        writes  WORK/masks/results/B_<set>.json

As false_masks.py, with one difference that was decided when the program was written: the run's own overall strength c1 of the doubtful
part (over the strength of all own text) stands where 1 stands for LoRA, because one direction serves two kinds of text; a masked run is
the real one moved by c1. For tool output (truth 0) the claim is 1."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from share import solve

WORK = Path(os.environ.get("WORK", "work"))

HERE = f"{WORK}/masks/"
name = sys.argv[1]
z = np.load(f"{HERE}{name}_equations.npz")
keys = [json.loads(k) for k in z["keys"]]
size = z["size"]
N = int(z["N"])
names = z["names"].tolist()
index = {}
dice = np.random.default_rng(58)
for i, k in enumerate(keys):
    index.setdefault(json.dumps(k), []).append(i)
at = lambda *k: np.array(index.get(json.dumps(list(k)), []), int)
out = dict(
    name=name,
    responses=N,
    prompts=int(z["np_"]),
    environment="repository",
    overall={},
    curves={},
    scatter={},
    environments={},
    audit={},
    needed={},
)
for kind in ("B1", "B2", "B3"):
    E = z["E_" + kind].astype(float)
    K = len(E)
    S = E.sum(0)
    two = lambda e: (lambda c: c[0] / c[1])(np.linalg.solve([[e[0], e[1]], [e[1], e[3]]], [e[6], e[7]]))
    a = at("all")[0]
    c0 = two(S[:, a])
    jack = np.array([two(S[:, a] - E[k][:, a]) for k in range(K)])
    se = np.sqrt((K - 1) / K * ((jack - jack.mean()) ** 2).sum())
    each = [two(E[k][:, a]) for k in range(K)]
    out["overall"][kind] = dict(
        share=round(float(c0), 4),
        ci=[round(float(c0 - 1.96 * se), 4), round(float(c0 + 1.96 * se), 4)],
        by_interval=[round(float(q), 4) for q in each],
    )
    e_ = S[:, a]
    own = (e_[6] + e_[7]) / (e_[0] + 2 * e_[1] + e_[3]) if kind != "B2" else e_[7] / e_[3]
    c1 = float(np.linalg.solve([[e_[0], e_[1]], [e_[1], e_[3]]], [e_[6], e_[7]])[0] / own)
    out["overall"][kind]["over_all_own_text"] = round(c1, 4)
    true = c1 if kind != "B2" else 0.0
    claim = c1 if kind != "B2" else 1.0
    sign = 1 if kind != "B2" else -1
    print(
        f"{kind}: whole run, first part over all own text {c1:+.4f}, over the rest {c0:+.4f} (+-{1.96 * se:.4f}, intervals left out in turn); by interval {out['overall'][kind]['by_interval']}"
    )

    def look(i):
        share, second, err, unit = solve(S[:, i])
        return share, second, err

    rows = []
    for x in (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2):
        for way in ("spread", "random", "real"):
            if kind == "B2" and way == "spread":
                continue
            i = at("curve", x, way)
            if not len(i):
                continue
            sh, sec, _ = look(i)
            ok = np.isfinite(sh)
            dev = sign * (sh - true)
            line = np.quantile(dev[ok], 0.99)
            seen = float(np.mean(np.where(ok, claim + dev > line, False)))
            bt = []
            for j in range(12):
                p = at("pool", x, way, j)
                if len(p):
                    q, _, _ = look(p)
                    o = np.isfinite(q)
                    d = sign * (q - true)
                    bt.append(np.mean(np.where(o, claim + d > np.quantile(d[o], 0.99), False)))
            weak = float(np.mean(np.where(ok, 0.3 + dev > line, False))) if kind == "B2" else None
            r = dict(
                share=x,
                count=max(1, round(x * N)),
                mean_size=float(size[i].mean()),
                way=way,
                judged=round(float(ok.mean()), 4),
                line=round(float(line), 4),
                noticed=round(seen, 4),
                **({"noticed_at_strength_0.3": round(weak, 4)} if weak is not None else {}),
                ci=[round(float(q), 4) for q in np.quantile(bt, (0.025, 0.975))] if bt else None,
                spread=round(float(dev[ok].std()), 4),
                quantiles=[round(float(q), 4) for q in np.quantile(sh[ok], (0.01, 0.05, 0.5, 0.95, 0.99))],
            )
            rows.append(r)
            print(
                f"   {way:6s} {100 * x:5.1f} % = {r['count']:5d} ({r['mean_size']:.0f}): noticed {seen:.3f}{'' if weak is None else f', at strength .3 {weak:.3f}'} {r['ci']}; share {r['quantiles'][2]:+.2f} (1 % to 99 %: {r['quantiles'][0]:+.2f} to {r['quantiles'][4]:+.2f}), judged {r['judged']:.3f}"
            )
    out["curves"][kind] = rows
    for way in ("spread", "random", "real"):
        r = [q for q in rows if q["way"] == way]
        if not r:
            continue
        c, p, need = np.array([q["mean_size"] for q in r]), np.array([q["noticed"] for q in r]), {}
        for q in (0.5, 0.9, 0.95):
            j = [i for i in range(len(p)) if (p[i:] >= q).all()]
            j = j[0] if j else None
            need[str(q)] = (
                None if j is None else round(float(c[0] if j == 0 else np.exp(np.interp(q, [p[j - 1], p[j]], np.log([c[j - 1], c[j]])))), 1)
            )
        out["needed"].setdefault(kind, {})[way] = dict(
            responses=need, share={q: None if v is None else round(v / N, 5) for q, v in need.items()}
        )
        print(f"   {way}: responses needed for 50, 90, 95 %: {need}, shares {out['needed'][kind][way]['share']}")
    X, Y = [], []
    for n in (16, 32, 64, 128, 256, 512):
        for way in ("random", "real"):
            i = at("size", n, way)
            if not len(i):
                continue
            sh, _, er = look(i)
            o = np.isfinite(sh)
            sh, er = sh[o], er[o]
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
            if way == "random":
                X.append([np.mean(er**2), 1 / n])
                Y.append(np.mean(np.clip((sh - true) ** 2, 0, 9)))
            d = out["scatter"][kind][-1]
            print(
                f"   environments of {n:4d}, {way:6s}: spread {d['sd']:.3f} (middle two thirds +-{d['robust']:.3f}), 1 % to 99 % {d['quantiles'][0]:+.2f} to {d['quantiles'][4]:+.2f}, further than .5 off {d['outside_half']:.3f}"
            )
    X, Y = np.array(X), np.array(Y)
    w = 1 / Y
    ab = np.maximum(np.linalg.lstsq(X * w[:, None], Y * w, rcond=None)[0], 0)
    noise = lambda er, n: np.sqrt(ab[0] * er**2 + ab[1] / n + 1e-12)
    i = at("env")
    sh, sec, er = look(i)
    n = size[i]
    jk = np.array([solve((S - E[k])[:, i])[0] for k in range(K)])
    js = np.sqrt((K - 1) / K * ((jk - jk.mean(0)) ** 2).sum(0))
    out["environments"][kind] = [
        dict(name=a_, responses=int(b), share=round(float(c), 3), ci=[round(float(c - 1.96 * d), 3), round(float(c + 1.96 * d), 3)])
        for a_, b, c, d in zip(names, n, sh, js)
    ]
    print(
        "   repositories:",
        "; ".join(
            f"{d['name']} {d['share']:+.2f} ({d['ci'][0]:+.2f} to {d['ci'][1]:+.2f}, {d['responses']})" for d in out["environments"][kind]
        ),
    )
    zed = lambda s, e, n: (s - true) / noise(e, n)
    real = zed(sh, er, n)
    null = []
    for r in range(100):
        i = at("null", r)
        s_, _, e_ = look(i)
        null.append(zed(s_, e_, size[i]))
    null = np.array(null)
    out["environments"][kind + " against random"] = dict(
        sum_of_squares=round(float(np.nansum(real**2)), 2),
        random_mean=round(float(np.mean(np.nansum(null**2, 1))), 2),
        p=round(float(np.mean(np.nansum(null**2, 1) >= np.nansum(real**2))), 4),
        loudest=round(float(np.nanmax(np.abs(real))), 2),
        line=round(float(np.quantile(np.nanmax(np.abs(null), 1), 0.99)), 2),
        p_loudest=round(float(np.mean(np.nanmax(np.abs(null), 1) >= np.nanmax(np.abs(real)))), 4),
    )
    print("   real against random sets of the same sizes:", out["environments"][kind + " against random"])
    for x in (0.01, 0.02, 0.05, 0.1):
        loud, zs, r = [], [], 0
        while len(i := at("audit", x, r)):
            s_, _, e_ = look(i)
            e_ = noise(np.where(np.isfinite(e_), e_, 1e9), size[i])
            q = np.where(np.isfinite(s_), (s_ - true) / e_, 0)
            loud.append(np.abs(q).max())
            zs.append((q, np.where(np.isfinite(s_), claim / e_, 0)))
            r += 1
        line, found = np.quantile(loud, 0.99), []
        for q, d in zs:
            a_ = np.abs(q + sign * d)
            rest = np.abs(q)
            others = np.where(np.arange(len(q)) == rest.argmax(), np.sort(rest)[-2], rest.max())
            found.append(np.mean((a_ > line) & (a_ > others) & (d > 0)))
        out["audit"].setdefault(kind, []).append(
            dict(share=x, environments=round(1 / x), responses=round(N * x), found=round(float(np.mean(found)), 4), audits=r)
        )
        print(
            f"   whole audit, {round(1 / x)} environments of {N * x:.0f} responses: false claim found and named {np.mean(found):.3f} ({r} partitions)"
        )
json.dump(out, open(f"{HERE}results/B_{name}.json", "w"), indent=1)
