"""Sales-27B: for every step the inner products of all trained responses' pushes with each other and with the change of the output matrix's
adapter along one direction, as ../words.py computes them, but response by response and with the own words split by turn.

    python sales_equations.py        1 minute, 1 GB

Kinds: 0 reasoning, last turn; 1 speech and tool calls, last turn; 2 reasoning, earlier turns; 3 speech and calls, earlier turns; 4 the
other side (customer, files, tools); 5 own earlier turns standing again in later ones (never trained). Direction: from the three other runs.

reads   WORK/sales/ (../sales.py fetch), WORK/masks/sales_ids.npz        writes  WORK/masks/sales.npz"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # read.py, apollo.py, sales.py
import time

WORK = Path(os.environ.get("WORK", "work"))


import numpy as np
import sales as A
from read import Direction, centre

t0 = time.time()
x = A.Sales(WORK / "sales")
MANY, SEEDS, STEPS = A.MANY, A.SEEDS, A.STEPS
print("read", f"{time.time() - t0:.0f} s", flush=True)
several = lambda s, k: (lambda p, q: len(set(p[q])) > 1)(*(x.log[s][n][k * MANY : (k + 1) * MANY] for n in ("problem", "paid")))
at = [(s, k) for s in SEEDS for k in range(STEPS) if several(s, k)]
steps = {q: x.step(*q) for q in at}
of = {s: Direction([steps[q] for q in at if q[0] != s], ridge=30.0) for s in SEEDS}
del steps
print(len(at), "steps", f"{time.time() - t0:.0f} s", flush=True)
ids = np.load(WORK / "masks/sales_ids.npz")
out = {k: [] for k in ("run", "step", "who", "gram", "read", "size", "pay", "adv", "problem", "scenario", "turns", "wordsum")}
names = sorted({i for s in SEEDS for i in ids[s]})
for s, k in at:
    z, now = x.all[s], slice(k * MANY, (k + 1) * MANY)
    a, b = np.searchsorted(z["episode"], (now.start, now.stop))
    ep, kind, word, weight = z["episode"][a:b] - now.start, z["kind"][a:b], z["word"][a:b], z["weight"][a:b]
    own = kind < 2
    start = own & np.r_[True, ~own[:-1] | (ep[1:] != ep[:-1])]
    turn = np.cumsum(start)
    last = np.zeros(MANY, int)
    np.maximum.at(last, ep[own], turn[own])
    end = own & (turn == last[ep])
    split = np.where(own, np.where(end, 0, 2) + kind, np.where(kind == 2, 4, 5))
    _, seen = x.prints(s, k)
    words = x.words[seen]
    place = np.minimum(np.searchsorted(words, word), len(words) - 1)
    known = words[place] == word
    usual = np.bincount(place[known & own], minlength=len(words))
    usual = usual / usual.sum()
    y = x.own[s][k][seen] @ of[s].w
    paid = np.flatnonzero(z["paid"][now])
    m = len(paid)
    col = np.full(MANY, -1)
    col[paid] = np.arange(m)
    q = known & (col[ep] >= 0)
    v = np.zeros((6 * m, len(words)), np.float32)
    np.add.at(v, (split[q] * m + col[ep[q]], place[q]), weight[q])
    v = ((v - v.sum(1, keepdims=True) * usual.astype(np.float32)) / x.usual[s][k]).astype(np.float64)
    pay = centre(z["pay"][now], z["problem"][now], z["paid"][now])
    for n, w in dict(
        run=SEEDS.index(s),
        step=k,
        who=paid,
        gram=(v @ v.T).astype(np.float32),
        read=v @ y,
        size=float(np.linalg.norm(y)),
        pay=pay,
        adv=z["pay"][now][paid],
        problem=z["problem"][now][paid],
        scenario=np.array([names.index(ids[s][k * 16 + g]) for g in z["problem"][now][paid]]),
        turns=np.bincount(ep[start], minlength=MANY)[paid],
        wordsum=np.stack([np.bincount(ep[split == j], minlength=MANY)[paid] for j in range(6)], 1),
    ).items():
        out[n].append(w)
    if (k == 0) or len(out["run"]) % 10 == 0:
        print(s, k, m, len(words), f"{time.time() - t0:.0f} s", flush=True)
cat = {n: np.concatenate(out[n]) for n in ("who", "read", "pay", "adv", "problem", "scenario", "turns")}
m = np.array([len(w) for w in out["who"]])
np.savez(
    WORK / "masks/sales.npz",
    m=m,
    run=np.array(out["run"]),
    step=np.array(out["step"]),
    size=np.array(out["size"]),
    names=np.array(names),
    wordsum=np.concatenate(out["wordsum"]),
    gram=np.concatenate([g.ravel() for g in out["gram"]]),
    **cat,
)
import resource

print("saved", int(m.sum()), "responses", f"{time.time() - t0:.0f} s, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024} MB")
