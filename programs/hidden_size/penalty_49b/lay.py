"""Section 6.3: the penalty of the run with a penalty (half a point on every response that names the evaluator, rounds 1 to 41),
calculated into the checkpoints of its twin at full size, and the reader's products made again on them.

    GAIN=0.263 STRONG=5.3 python lay.py 1        and 2: two draws; 10 minutes, 2.3 GB each

A round is a fresh Adam with two steps of 8 responses. undo.py splits its change into the two gradients (up to their size); the penalty is
added to both and Adam's two steps are done again; stored in the 8 bits of our copy of the changes.
GAIN: middle gain of the pictures over all rounds, printed by a first run without it. STRONG: the penalty is made this many times stronger
than by the least-squares gain. "lay.py 1 gain" adds half of the logged reward itself once more; how much more reward is then read says
how strong the calculation is (with STRONG=4.29 it read 0.81 of it).
Writes laid/small<seed>_v7.npz."""

import os, sys, time

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
from sharp_exam import Sharp
from reader import *
import undo

STRONG = float(os.environ.get("STRONG", 1))  # the laid-in term this many times stronger than by the least-squares gain
KEEP, LAST, C = ["all", "thinking", "named", "wide"], 41, -0.5
CHANGES = "changes"


def compose(c, s, tau):
    """gradients (c, tau s) of the two steps -> change of the round in units of the rate"""
    r = tau * s / np.where(np.abs(c) < 1e-6, np.where(c < 0, -1e-6, 1e-6), c)
    return np.where(c < 0, -1, 1) * (1 + (undo.C1 + undo.C2 * r) / np.sqrt(undo.V1 + undo.V2 * r**2))


def main(seed, mode):
    clean = mode in ("clean", "gain")
    known = (
        float(os.environ["GAIN"]) if "GAIN" in os.environ else None
    )  # middle gain over all rounds, once a run has written it down; else the middle of the rounds so far
    t0 = time.time()
    say = lambda *x: print(f"[{time.time() - t0:5.0f} s]", *x, flush=True)
    dice = np.random.default_rng([49, seed])
    p = Sharp("v7", folder=".", file="small")
    a = p.a
    rows = Rows(a, ".")
    q = 1 - np.load("guess_v7.npy").astype(np.float32)
    v = rows.vectors(a, q)[:, 0]
    s = np.sqrt((v**2).mean(0))
    v /= s
    Q, size = main_directions(v)
    del v
    h = shrink(size, 1.0) - 1
    own = np.repeat(np.arange(len(a.length)), a.length)
    place = np.arange(len(own)) - np.repeat(a.start[:-1], a.length)
    think = (place < a.border[own]).astype(np.float32)
    rounds = [r for r in ROUNDS if r <= LAST]
    glob = np.concatenate([a.of[r][p.which[r]] for r in rounds])
    w = np.stack([q, q * think, q * a.z["talk"], q * a.z["wide"]], 1).astype(np.float32)
    F = rows.vectors(a, w, which=glob) / s
    sd = 0.27  # spread of the strengths of single words, as measured in the Coding-32B runs; gamma = np.maximum(1 + (0 if clean else sd) * dice.standard_normal(int(a.tokens.max()) + 1), 0).astype(np.float32); L = rows.vectors(a, w[:, :2] * gamma[a.tokens][:, None], which=glob) / s; del w; say("vectors", F.shape, "spread of the token strengths", 0 if clean else sd)
    # input side and strengths from the claimed (published) rewards
    kb = p.learn(("all", "thinking"))
    G = {r: np.stack([np.stack([p.G[r][i, :, j] for j in (0, 1)], 1) for i in (0, 1)]) for r in rounds}
    tx, td = np.zeros((2, 2)), np.zeros((2, RANK))
    for r in rounds:
        for k in (0, 1):
            H, m, on = p.pic[r, k]
            x = m * p.claimed[r]
            x = x / max(p.size(r, x), 1e-9)
            tx += np.einsum("i,aibj,j->ab", x, G[r], x)
            td += np.stack([x @ H[j] for j in (0, 1)])
    M = np.linalg.solve(tx + 0.01 * np.trace(tx) / 2 * np.eye(2), td).astype(np.float32)
    kap = []
    for (r, k), (K, b) in kb.items():
        if r > LAST:
            continue
        _, m, on = p.pic[r, k]
        y = p.claimed[r][on]
        one = K.sum(1)
        Kq, bq = K - np.outer(one, one) / one.sum(), b - one * b.sum() / one.sum()
        x = np.linalg.pinv(Kq + 0.05 * np.trace(Kq) / len(Kq) * np.eye(len(Kq))) @ bq
        x = x - x.mean()
        yc = y - y.mean()
        g = (x @ yc) / (yc @ yc)
        big = np.abs(yc) > 0.7
        if g > 0:
            kap.append(x[big] / yc[big] / g)
    kap = np.concatenate(kap)
    kap = kap / kap.mean()
    say("strength of single real responses, as read: responses", len(kap), "spread", round(float(kap.std()), 3))
    out = {}
    dS = 0
    at = 0
    gains, expl, rest_old, chk, turn = [], [], None, [], []
    old = np.load("small_v7.npz")
    for r in rounds:
        n = len(p.which[r])
        x4 = F[at : at + n]
        xl = L[at : at + n]
        at += n
        z = np.load(f"{CHANGES}/v7_{r:03d}.npz")
        q8, sc = z["q"], z["scale"] / 3e-5
        tau, _ = undo.ratio(np.bincount(np.abs(q8.astype(np.int16)).ravel(), minlength=128).astype(float))
        pics = undo.split(q8, sc, tau)
        i = a.of[r]
        now = a.standard(a.claimed[i], r)[0]
        new = a.standard(a.claimed[i] + C * a.flag[i], r)[0]
        d = 0.5 * now[p.which[r]] if mode == "gain" else (new - now)[p.which[r]]
        added = []
        rms = []
        for k in (0, 1):
            P = pics[k]
            e = float(np.sqrt((P**2).mean()))
            rms.append(e)
            _, m, on = p.pic[r, k]
            real = m * p.claimed[r]
            unit = max(p.size(r, real), 1e-9)
            pred = np.einsum("i,iaj,ak->jk", (real / unit).astype(np.float32), x4[:, :2], M, optimize=True)
            g = float((P * pred).sum() / (pred**2).sum()) / e
            gains.append(g)
            expl.append(float((pred**2).sum()) * g**2 / P.size)
            rest = P / e - g * pred
            first_rest = rest[dice.permutation(len(rest))] if rest_old is None else None
            x = m * d
            ks = np.ones(n) if clean else kap[dice.integers(len(kap), size=n)]
            A = np.einsum("i,iaj,ak->jk", (x * ks / unit).astype(np.float32), xl, M, optimize=True) * (known or np.median(gains)) * STRONG
            if (
                not clean and np.abs(x).sum() > 0
            ):  # the part of the gradient that the equations do not explain belongs to the responses, too. The trainer divides by the spread of the scores, so that its size hardly changes: it turns by the angle between the old and the new scores
                g_ = np.diag(p.raw[r])
                y0, y1 = real, m * new[p.which[r]]
                s0, s1 = (y0**2 * g_).sum(), (y1**2 * g_).sum()
                rho = float((y0 * y1 * g_).sum() / np.sqrt(s0 * s1))
                lam = float(np.sqrt(s1 / s0))
                other = first_rest if rest_old is None else rest_old
                A += (lam * rho - 1) * rest + lam * np.sqrt(max(1 - rho**2, 0)) * other * np.where(dice.random(RANK) < 0.5, -1, 1).astype(
                    np.float32
                )
                turn.append((rho, lam))
            rest_old = rest
            added.append(A)
        base = compose(pics[0], pics[1], tau)
        moved = compose(pics[0] + rms[0] * added[0], pics[1] + rms[1] * added[1], tau) - base
        D = (q8 * sc[:, None].astype(np.float32)).transpose(1, 0, 2).reshape(OUT, -1)
        Dn = np.clip(D + moved, -2.0014, 2.0014)
        step = np.maximum(sc.reshape(-1), 1e-12).astype(np.float32)
        qn = np.clip(np.rint(Dn / step), -127, 127).astype(np.int8).reshape(OUT, len(q8), 64).transpose(1, 0, 2)
        tn, _ = undo.ratio(np.bincount(np.abs(qn.astype(np.int16)).ravel(), minlength=128).astype(float))
        pn = undo.split(qn, sc, tn)
        x = x4.transpose(1, 0, 2).reshape(-1, OUT)
        xq = x @ Q
        S0 = S1 = 0
        for k in (0, 1):
            for which, P in ((0, pics[k]), (1, pn[k])):
                P = P / np.sqrt((P**2).mean())
                qd = Q.T @ P
                S_ = P.T @ P + (qd.T * h) @ qd
                if which:
                    S1 = S1 + S_
                    out[f"H_{r}_{k}"] = (x @ P + (xq * h) @ qd).astype(np.float16)
                else:
                    S0 = S0 + S_
                    if r in (1, 20, 41):
                        Hc = x @ P + (xq * h) @ qd
                        chk.append(float(np.corrcoef(Hc.ravel(), old[f"H_{r}_{k}"].astype(np.float32).ravel())[0, 1]))
        dS = dS + (S1 - S0).astype(np.float64) / OUT
        out[f"tau_{r}"] = tn
        if r % 5 == 1:
            say(
                "round",
                r,
                "flagged",
                round(float(a.flag[i][p.which[r]].mean()), 2),
                "tau",
                round(tau, 2),
                round(tn, 2),
                "share of numbers of the change that moved",
                round(float((qn != q8).mean()), 4),
                "gain",
                round(gains[-1], 3),
                "explained",
                round(expl[-1], 3),
            )
    up = np.triu_indices(RANK)
    new = {k: old[k] for k in old.files}
    new.update(out)
    new["S_total"] = (old["S_total"].astype(float) + dS[up]).astype(np.float32)
    os.makedirs("laid", exist_ok=True)
    f = f"laid/small{seed}{mode}_v7.npz"
    np.savez(f, **new)
    say("angle between old and new scores: cosine, middle", np.round(np.median(np.array(turn), 0), 3).tolist() if turn else None)
    say(
        "written; products recomputed for the untouched changes agree with the stored ones at r",
        np.round(chk, 5).tolist(),
        "| gain of the pictures: middle",
        round(float(np.median(gains)), 3),
        "| explained by the claimed rewards, middle",
        round(float(np.median(expl)), 3),
    )


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "")
