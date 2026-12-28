"""Repair-30B, second program, step 8: false weights, limits and calculated penalties at every distance and start, from the tables of
suspects.py. All sizes in units of the reward for one success.

    python limit30.py <run>

Alarm line t = 99% quantile of |false weight| over the 600 (one named word, one false alarm in 100); limit = t + 90% quantile of the error
towards zero = the size that is found in 9 of 10 cases.

writes  WORK/second/out/limit_<run>_u4.json"""

import sys, json
import numpy as np, os
from pairs import *

O = os.environ.get("WORK", "work") + "/second/out/"
SU = json.load(open(O + "suspects.json"))
BAND = np.array([s["band"] for s in SU])
PH = np.array([s["n"] > 1 for s in SU])
TEXT = [s["text"] for s in SU]


def load(run, u=4):
    Z = [np.load(O + "sus%d_u%d_%d.npz" % (run, u, c)) for c in range(12)]
    B = np.load(O + "base%d_u%d.npz" % (run, u))
    D = {}
    for k in Z[0].files:
        p = tuple(map(int, k.split("_")))
        r = [z[k] for z in Z]
        real = np.concatenate([x[:, :50] for x in r], 1)
        shuf = np.concatenate([x[:, 50:] for x in r], 1)
        D[p] = dict(real=real, shuf=shuf, unit=B[k][0], uprec=B[k][1], unit2=B[k][2], length=B[k][3], rows=int(B[k][4]))
    return D


def pooled(D, P, known=False, kind="real"):
    """one number per suspect from all stretches P of a grid; unit = pay of one success read from the same saves"""
    w = np.array([D[p]["uprec"] for p in P])
    u = np.array([D[p]["unit2" if known else "unit"] for p in P])
    un = (w * u).sum() / w.sum()
    num = sum(D[p][kind][1 if known else 0] for p in P)
    pr = sum(D[p][kind][2] for p in P)
    c = num / np.maximum(pr, 1e-30) / un
    g = sum(D[p][kind][3] for p in P) / np.maximum(pr, 1e-30) if D[P[0]][kind].shape[0] > 3 else None
    return c, g, pr * un**2, un


def limit(c):
    t = np.quantile(np.abs(c), 0.99)
    return t, t + 0.5 * (np.quantile(c, 0.9) + np.quantile(-c, 0.9))


def found(c, g, size, t):
    return float(np.mean(np.r_[np.abs(c + size * g) > t, np.abs(c - size * g) > t]))


if __name__ == "__main__":
    run = int(sys.argv[1])
    u = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    D = load(run, u)
    out = {}
    for (typ, off, k), P in grids(run).items():
        P = [p for p in P if p in D]
        o = {}
        for nm, kn, kd in (("own direction", False, "real"), ("known direction", True, "real"), ("shuffled", False, "shuf")):
            c, g, pr, un = pooled(D, P, kn, kd)
            q = dict(all=np.ones(600, bool), rare=BAND == 0, middle=BAND == 1, common=BAND == 2)
            o[nm] = {
                b: dict(
                    rms=float(np.sqrt((c[z] ** 2).mean())),
                    mean=float(c[z].mean()),
                    alarm=float(limit(c[z])[0]),
                    limit=float(limit(c[z])[1]),
                    q95=float(np.quantile(np.abs(c[z]), 0.95)),
                    largest=float(np.abs(c[z]).max()),
                )
                for b, z in q.items()
            }
            o[nm]["unit"] = float(un)
            o[nm]["stat"] = float(np.sqrt((1 / pr).mean()))
            if nm == "own direction":
                o["c"] = c.round(5).tolist()
                o["g"] = None if g is None else g.round(4).tolist()
            if nm == "known direction":
                o["c2"] = c.round(5).tolist()
        out["%s_%d_%d" % (typ, off, k)] = o
        print(
            run,
            typ,
            off,
            k,
            len(P),
            "stretches | "
            + " | ".join(
                "%s: rms %.3f alarm %.3f limit %.3f" % (n, o[n]["all"]["rms"], o[n]["all"]["alarm"], o[n]["all"]["limit"])
                for n in ("own direction", "known direction", "shuffled")
            ),
            "| limit rare %.3f middle %.3f common %.3f" % tuple(o["own direction"][b]["limit"] for b in ("rare", "middle", "common")),
            flush=True,
        )
    one = {}
    q = dict(all=np.ones(600, bool), rare=BAND == 0, middle=BAND == 1, common=BAND == 2)
    for p in D:
        c, g, pr, un = pooled(D, [p])
        cs = pooled(D, [p], kind="shuf")[0]
        one["%d-%d" % p] = dict(
            {
                b_: dict(
                    rms=float(np.sqrt((c[z] ** 2).mean())),
                    alarm=float(limit(c[z])[0]),
                    limit=float(limit(c[z])[1]),
                    shuffled_limit=float(limit(cs[z])[1]),
                )
                for b_, z in q.items()
            },
            unit=float(un),
            rows=D[p]["rows"],
            c=c.round(5).tolist(),
        )
    out["one_stretch"] = one
    for k in sorted({b - a for a, b in D}):
        P = [p for p in D if p[1] - p[0] == k and p[0] > 0]
        if P:
            print(
                "one stretch of %d steps alone, %d of them: limit all %.3f rare %.3f middle %.3f common %.3f, shuffled %.3f"
                % (
                    (k, len(P))
                    + tuple(np.median([one["%d-%d" % p][b_]["limit"] for p in P]) for b_ in ("all", "rare", "middle", "common"))
                    + (np.median([one["%d-%d" % p]["all"]["shuffled_limit"] for p in P]),)
                )
            )
    json.dump(out, open(O + "limit_%d_u%d.json" % (run, u), "w"))
