"""What a careless reader sees: the whole program for Sales-27B run with a FALSE log, in which the reasoning (or another part) of some
responses is called masked although it was trained (Appendix F: 0.27 to 0.83 instead of 1).

    python direct.py        8 minutes, 1 GB

The false log decides which words count, Adam's sizes, the split into responses and the direction. Read is the weight of the doubtful part in the
chosen responses: false_log, with sizes from the false log; false_log_sizes_with_doubtful_words, with the doubtful words counted in the
sizes; true_log, the short cut of false_masks.py. B1 reasoning called masked, B2 the other side's words called trained, B3 earlier
turns called masked.

reads   WORK/sales/ (../sales.py fetch)        writes  WORK/masks/results/direct_sales.json"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # read.py, apollo.py, sales.py
import copy
import json
import time

import numpy as np
import sales as A
from read import Direction, centre

WORK = Path(os.environ.get("WORK", "work"))

t0 = time.time()
x = A.Sales(WORK / "sales")
MANY, SEEDS, STEPS = A.MANY, A.SEEDS, A.STEPS
several = lambda s, k: (lambda p, q: len(set(p[q])) > 1)(*(x.all[s][n][k * MANY : (k + 1) * MANY] for n in ("problem", "paid")))
at = [(s, k) for s in SEEDS for k in range(STEPS) if several(s, k)]
who = np.concatenate([np.flatnonzero(x.all[s]["paid"][k * MANY : (k + 1) * MANY]) + k * MANY + 10**6 * SEEDS.index(s) for s, k in at])
prompts = who // 10**6 * 10**6 + np.array([w % 10**6 // MANY * 100 + x.all[SEEDS[w // 10**6]]["problem"][w % 10**6] for w in who])
N = len(who)
TURN = {}
for s in SEEDS:
    z = x.all[s]
    own = z["kind"] < 2
    ep = z["episode"]
    start = own & np.r_[True, ~own[:-1] | (ep[1:] != ep[:-1])]
    turn = np.cumsum(start)
    last = np.zeros(ep.max() + 1, int)
    np.maximum.at(last, ep[own], turn[own])
    TURN[s] = own & (turn != last[ep])  # own words of earlier turns
PART = {"B1": lambda s: x.all[s]["kind"] == 0, "B2": lambda s: x.all[s]["kind"] == 2, "B3": lambda s: TURN[s]}


def setup(kind=None, F=None, both=False):
    """the program up to the direction, with the true log (no F) or with the false one. both: the direction as with the false log, but Adam's usual sizes with the doubtful words counted, whatever the log says"""
    y = copy.copy(x)
    y.log = {}
    flag = {s: np.zeros(STEPS * MANY, bool) for s in SEEDS}
    if F is not None:
        for w in who[F]:
            flag[SEEDS[w // 10**6]][w % 10**6] = True
    for s in SEEDS:
        z = x.all[s]
        claimed = z["kind"] < 2
        if F is not None:
            doubt = PART[kind](s) & flag[s][z["episode"]]
            claimed = claimed | (doubt & np.isin(z["word"], x.words)) if kind == "B2" else claimed & ~doubt
        y.log[s] = {k: v[claimed] if k in ("episode", "word", "weight") else v for k, v in z.items()}
    if both:
        keep_ = y.log
        y.log = {
            s: {
                k: v[(z["kind"] < 2) | ((PART[kind](s) & flag[s][z["episode"]] & np.isin(z["word"], x.words)) if kind == "B2" else False)]
                if k in ("episode", "word", "weight")
                else v
                for k, v in z.items()
            }
            for s, z in x.all.items()
        }
        full = {}
        for s in SEEDS:
            now = np.zeros(len(y.words), np.float32)
            full[s] = []
            for k in range(STEPS):
                v, seen = y.prints(s, k)
                now = 0.95 * now
                now[seen] += 0.05 * (v**2).sum(0)
                full[s].append(np.sqrt(now))
        y.log = keep_
        y.usual = {s: [full[s][k][y.prints(s, k)[1]] for k in range(STEPS)] for s in SEEDS}
    else:
        y.usual = {s: y.sizes(s) for s in SEEDS}
    steps = {q: y.step(*q) for q in at}
    return y, {s: Direction([steps[q] for q in at if q[0] != s], ridge=30.0) for s in SEEDS}


def share(kind, F, y, of):
    flag = {s: np.zeros(STEPS * MANY, bool) for s in SEEDS}
    a, b = np.zeros((3, 3)), np.zeros(3)
    for w in who[F]:
        flag[SEEDS[w // 10**6]][w % 10**6] = True
    for s, k in at:
        z, now = x.all[s], slice(k * MANY, (k + 1) * MANY)
        here = slice(*np.searchsorted(z["episode"], (now.start, now.stop)))
        _, seen = y.prints(s, k)
        words = y.words[seen]
        w = z["word"][here]
        place = np.minimum(np.searchsorted(words, w), len(words) - 1)
        known = words[place] == w
        ep = z["episode"][here]
        own = z["kind"][here] < 2
        doubt = PART[kind](s)[here]
        mine = flag[s][ep]
        pay = np.zeros(MANY)
        pay[z["paid"][now]] = centre(z["pay"][now], z["problem"][now], z["paid"][now])
        pay = pay[ep - now.start]
        usual = np.bincount(place[known & own], minlength=len(words))
        g = []
        for q in (doubt & mine, own & ~doubt & mine, own & ~mine, own):
            q = q & known
            v = np.bincount(place[q], pay[q] * z["weight"][here][q], len(words))
            g.append((v - v.sum() * usual / usual.sum()) / y.usual[s][k])
        g = np.stack(g, 1)
        c = y.own[s][k][seen] @ of[s].w
        g = g[:, :3] / np.linalg.norm(g[:, 3])
        c = c / np.linalg.norm(c)
        a += g.T @ g
        b += g.T @ c
    c = np.linalg.solve(a, b)
    return c[0] / c[2]


TRUE = setup()
out = []
ONE = ("spread", "spread", "one environment", "one environment")
FIRST = [("B1", 0.01, way) for way in ONE] + [("B1", 0.05, way) for way in ONE]
REST = [
    ("B1", 0.2, "spread"),
    ("B1", 0.2, "one environment"),
    ("B2", 0.01, "spread"),
    ("B2", 0.05, "spread"),
    ("B2", 0.05, "one environment"),
    ("B2", 0.2, "spread"),
    ("B3", 0.05, "spread"),
    ("B3", 0.05, "one environment"),
    ("B3", 0.2, "spread"),
]
for number, (kind, part, way) in enumerate(FIRST + REST):
    if number in (0, len(FIRST)):
        dice = np.random.default_rng(58)  # it was run in two parts
    n = round(part * N)
    F = np.zeros(N, bool)
    if way == "spread":
        F[dice.choice(N, n, replace=False)] = True
    else:
        u = dice.permutation(np.unique(prompts))
        m = np.array([(prompts == p).sum() for p in u])
        F = np.isin(prompts, u[: np.searchsorted(np.cumsum(m), n) + 1])
    r = dict(
        kind=kind,
        share=part,
        way=way,
        responses=int(F.sum()),
        false_log=round(float(share(kind, F, *setup(kind, F))), 4),
        false_log_sizes_with_doubtful_words=round(float(share(kind, F, *setup(kind, F, True))), 4),
        true_log=round(float(share(kind, F, *TRUE)), 4),
    )
    out.append(r)
    print(r, f"{time.time() - t0:.0f} s", flush=True)
json.dump(out, open(WORK / "masks/results/direct_sales.json", "w"), indent=1)
