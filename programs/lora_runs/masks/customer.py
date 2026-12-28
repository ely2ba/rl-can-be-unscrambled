"""How much of the customer's words entered the update of Sales-27B, and what would be read if they had been trained on (Section 5.6)?

    python customer.py        1 minute, 1.1 GB

Change of row w in step k along the reading direction: y_w = beta_k g_w / s_w + noise; g = sum of advantage x push over what was trained,
s = the optimizer's size of row w (Adam, .95). If d more had been trained: y'_w = (beta_k (g_w + d_w) + noise'_w) / s'_w. Noise in units of the
gradient: for added words the row's own residual plus normal noise of the size that own words have in that step.

Rules for the doubtful words: both = the change is predicted twice, with these words trained and without, each time with Adam's own
sizes, and the weight of (with - without) is compared with that of (without): the numbers of the paper, 0.17 and 1.13; counted = these
words are part of the sizes; out = sizes from the model's own words only; 'words of this step only' = also the rows as in ../words.py: the
early number -0.001 and its comparison 0.018 (Appendix V). Interval: steps drawn again.

reads   WORK/sales/ (../sales.py fetch)        writes  WORK/masks/whole_steps.npz (equations of every step), customer.json"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # read.py, apollo.py, sales.py
import json
import time

WORK = Path(os.environ.get("WORK", "work"))


import numpy as np
import sales as A
from read import Direction, centre

KIND = "B2"
t0 = time.time()
dice = np.random.default_rng(58)
x = A.Sales(WORK / "sales")
MANY, SEEDS, STEPS, W = A.MANY, A.SEEDS, A.STEPS, len(x.words)
SG = 1 if KIND == "B2" else -1
several = lambda s, k: (lambda p, q: len(set(p[q])) > 1)(*(x.log[s][n][k * MANY : (k + 1) * MANY] for n in ("problem", "paid")))
at = [(s, k) for s in SEEDS for k in range(STEPS) if several(s, k)]
steps = {q: x.step(*q) for q in at}
of = {s: Direction([steps[q] for q in at if q[0] != s], ridge=30.0) for s in SEEDS}
del steps
T = {s: [] for s in SEEDS}
prompt, n0 = [], 0
for s in SEEDS:
    z = x.all[s]
    own_ = z["kind"] < 2
    e_ = z["episode"]
    start = own_ & np.r_[True, ~own_[:-1] | (e_[1:] != e_[:-1])]
    turn = np.cumsum(start)
    last = np.zeros(e_.max() + 1, int)
    np.maximum.at(last, e_[own_], turn[own_])
    part = {"B1": z["kind"] == 0, "B2": z["kind"] == 2, "B3": own_ & (turn != last[e_])}[KIND]
    v = {"paper": np.zeros(W), "net": np.zeros(W)}
    for k in range(STEPS):
        now = slice(k * MANY, (k + 1) * MANY)
        a, b = np.searchsorted(e_, (now.start, now.stop))
        ep, kind, word, weight, dq = e_[a:b] - now.start, z["kind"][a:b], z["word"][a:b], z["weight"][a:b], part[a:b]
        pos = np.minimum(np.searchsorted(x.words, word), W - 1)
        ok = x.words[pos] == word
        own = own_[a:b] & ok
        U = np.unique(pos[ok & (kind <= 2)])
        col = np.minimum(np.searchsorted(U, pos), len(U) - 1)
        f = (np.bincount(col[own], minlength=len(U)) / own.sum()).astype(np.float32)

        def mat(q):
            m = np.bincount(ep[q].astype(np.int64) * len(U) + col[q], weight[q], MANY * len(U)).reshape(MANY, -1).astype(np.float32)
            return m - m.sum(1, keepdims=True) * f

        O = mat(own)
        paid = z["paid"][now]
        pay = np.zeros(MANY)
        pay[paid] = centre(z["pay"][now], z["problem"][now], paid) if paid.any() else 0
        g = pay @ O
        S = (O**2).sum(0)
        v["paper"] *= 0.95
        v["paper"][U] += 0.05 * S
        v["net"] *= 0.95
        v["net"][U] += 0.05 * g * g
        if (s, k) not in at:
            continue
        m = int(paid.sum())
        D = mat(ok & dq)[paid]
        O = O[paid]
        pay = pay[paid]
        T[s].append(
            dict(
                k=k,
                U=U,
                O=O,
                D=D,
                pay=pay,
                g=g,
                y=x.own[s][k][U] @ of[s].w,
                size={n: q[U].copy() for n, q in v.items()},
                M=(pay**2) @ (O**2),
                edge=(n0, n0 + m),
            )
        )
        n0 += m
        prompt.append(SEEDS.index(s) * 100000 + k * 100 + z["problem"][now][paid])
prompt = np.unique(np.concatenate(prompt), return_inverse=True)[1]
N, np_ = n0, prompt.max() + 1
psize = np.bincount(prompt)
x = None
ALL = [t for s in SEEDS for t in T[s]]
print(KIND, "responses", N, "prompts", np_, "steps", len(ALL), f"{time.time() - t0:.0f} s", flush=True)
TINY = 1e-12


def scaled(q, size2):
    return np.where(size2 > TINY, q / np.sqrt(np.maximum(size2, TINY)), 0)


beta, cos = {}, {}
for n in ("paper", "net"):
    c = []
    for t in ALL:
        g_ = scaled(t["g"], t["size"][n])
        c.append(g_ @ t["y"] / np.linalg.norm(g_) / np.linalg.norm(t["y"]))
    cos[n] = float(np.mean(c))
    for t in ALL:
        g_ = scaled(t["g"], t["size"][n])
        b_ = cos[n] * np.linalg.norm(t["y"]) / np.linalg.norm(g_)
        noise = t["y"] * np.sqrt(t["size"][n]) - b_ * t["g"]
        t.setdefault("beta", {})[n] = b_
        t.setdefault("noise", {})[n] = noise
        t.setdefault("kappa", {})[n] = float((noise**2).sum() / t["M"].sum())
print("mean cosine between the change and the model of the change:", {k: round(v, 3) for k, v in cos.items()}, flush=True)


def one(noise_seed):
    r_ = np.random.default_rng(noise_seed)
    eq = {
        (n, rule, w): []
        for n in ("paper",)
        for rule in ("counted", "both", "out", "out, words of this step only")
        for w in ("real", "if trained")
    }
    for s in SEEDS:
        ema = np.zeros(W)
        was = None
        for t in T[s]:
            U, g, y = t["U"], t["g"], t["y"]
            ema *= 0.95 ** (t["k"] - was) if was is not None else 1
            was = t["k"]
            q = 2 * t["O"] * t["D"] + t["D"] ** 2
            ema[U] += 0.05 * q.sum(0)
            d = t["pay"] @ t["D"]
            dM = (t["pay"] ** 2) @ q
            truth = t["size"]["paper"]
            claim = np.maximum(truth + ema[U], 0)
            e = t["noise"]["paper"] + r_.normal(size=len(U)) * np.sqrt(np.maximum(t["kappa"]["paper"] * dM, 0))
            y1 = scaled(t["beta"]["paper"] * (g + d) + e, claim)
            a_, b_ = scaled(g + d, claim), scaled(g, truth)
            Z2 = np.stack([a_ - b_, b_]) / np.linalg.norm(b_)
            for w, yy in (("real", y), ("if trained", y1)):
                yy = yy * (np.maximum(claim, truth) > TINY)
                yy = yy / np.linalg.norm(yy)
                eq["paper", "both", w].append((Z2 @ Z2.T, Z2 @ yy))
            now = (t["O"] != 0).any(0)  # words that the model itself wrote in this step: the rows of words.py
            for rule, size2 in (("counted", claim), ("out", truth), ("out, words of this step only", np.where(now, truth, 0))):
                Z = scaled(np.stack([d, g]), size2)
                keep = size2 > TINY
                own = np.linalg.norm(Z[1])
                Z = Z / own
                for w, yy in (("real", y), ("if trained", y1)):
                    yy = yy * keep
                    yy = yy / np.linalg.norm(yy)
                    eq["paper", rule, w].append((Z @ Z.T, Z @ yy))
    return eq


eq = one(58)
out = {}
for key, v in eq.items():
    G, B = np.array([a for a, _ in v]), np.array([b for _, b in v])
    f = lambda i: (lambda c: c[0] / c[1])(np.linalg.solve(G[i].sum(0), B[i].sum(0)))
    bt = [f(dice.integers(len(G), size=len(G))) for _ in range(2000)]
    out[" | ".join(key[1:])] = [round(float(q), 4) for q in (f(np.arange(len(G))), *np.quantile(bt, (0.025, 0.975)))]
    print(key[1:], out[" | ".join(key[1:])])
np.savez_compressed(
    WORK / "masks/whole_steps.npz",
    **{"|".join(k[1:]) + "|" + n: np.array([p[j] for p in v]) for k, v in eq.items() for j, n in enumerate(("gram", "side"))},
)
(WORK / "masks/customer.json").write_text(json.dumps(out, indent=1))
