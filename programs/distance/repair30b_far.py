"""The first Repair-30B run, read from checkpoints further and further apart.

The reader of record (programs/full_weights/reader.py) with less memory: single steps stay apart, 32-bit numbers. It reads every
stretch of <steps> steps that fits between the checkpoints of step 10 and step 200 (stretches of 100 steps begin at 10 and 100).

    WORK=<folder> python programs/distance/repair30b_far.py 20,30,40,50,70,100,190      14 minutes, 1 GB
    WORK=<folder> python programs/distance/repair30b_far.py 10 0                        the 93.6% of the paper at ten steps

The second argument chooses the reading direction. 1 (the rule): the direction of steps 100 to 110. 0: the direction of the
imitation run, with nine steps before the stretch instead of six; it gives the paper's number at ten steps.

reads   WORK/logs/own_1_<step>.npz          compact log of one step (programs/full_weights/compact_log.py)
        WORK/hd/h1_<A>_<A+10>.npz           movement of every row of the output matrix along both directions (head.py there)
writes  WORK/distance/far_<steps>_<direction>.npz
            rows  start of the stretch, step, place in the step, prompt, success, tokens with loss, successes of the prompt,
                  logged responses of the prompt, reading
            res   start, end, share of pairs named rightly, its error, pairs, prompts"""

import os
import sys
import time
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

WORK = Path(os.environ.get("WORK", "work"))
LOGS, ROWS, OUT = WORK / "logs", WORK / "hd", WORK / "distance"
V, UPDATES = 151936, 4  # words that the model knows; updates in a step


def log(k):
    file = LOGS / f"own_1_{k:03d}.npz"
    if not file.exists():  # step 50 is missing
        return None
    with np.load(file, allow_pickle=False) as z:
        return {q: z[q] for q in ("a", "w", "d", "grp", "score", "nown")}


def share(k, a, c):
    """how much of a push made in step k stands in the change from checkpoint a to checkpoint c, mean over the updates of the step"""
    out = 0.0
    for r in range(1, UPDATES + 1):
        n = UPDATES * (c - k) + (UPDATES - r) + 1
        lost = 0 if k > a else UPDATES * (a - k) + (UPDATES - r) + 1
        out += (0 if k > c else 0.9**lost - 0.9**n) / UPDATES
    return out


class Past:
    """sum of d^2 and of d over all steps so far, with Adam's decay of .999 for each update"""

    def __init__(self):
        self.k, self.v, self.lam, self.m = 0, np.zeros(V), np.zeros(V), 0.0

    def upto(self, c):
        while self.k < c:
            self.k += 1
            one, decay = log(self.k), 0.999**UPDATES
            self.v *= decay
            self.lam *= decay
            self.m = self.m * decay + 1
            if one is not None:
                self.v += np.bincount(one["w"], weights=one["d"].astype(float) ** 2, minlength=V)
                self.lam += np.bincount(one["w"], weights=one["d"], minlength=V)
        return self.v / self.m, self.lam / self.m


def solve(a, c, y, p, past, before=6, lam=1.0, rounds=60, floor=0.03):
    """y: movement of the rows from checkpoint a to c along the direction; p: how exactly it is known"""
    parts, table, off = [], [], 0
    v, la = past.upto(c)
    s = np.sqrt(v + floor**2)
    for k in range(max(1, a - before), c + 1):
        one = log(k)
        if one is None:
            continue
        n = len(one["grp"])
        push = (one["d"] * share(k, a, c) / s[one["w"]]).astype(np.float32)
        parts.append((slice(off, off + n), one["a"].astype(np.int32), one["w"], push))
        good, g = one["score"] > 0.5, one["grp"]
        columns = [np.full(n, k), np.arange(n), g, good, one["nown"], np.bincount(g, weights=good)[g], np.bincount(g)[g]]
        table.append(np.stack(columns, 1).astype(np.int32))
        off += n
    T, used, e2 = np.concatenate(table), np.zeros(V, bool), np.zeros(V)
    for _, _, w, x in parts:
        used[w] = True
        e2 += np.bincount(w, weights=x.astype(float) ** 2, minlength=V)
    ok = used & (p > 0)
    noise2 = np.median(p[ok]) / np.maximum(p, 1e-9)
    q = ok & (e2 > np.median(e2[ok]))
    sc = np.sqrt(max(np.median(y[q] ** 2), 1e-9) / np.median(e2[q]))
    om = np.where(ok, 1 / (noise2 * np.median(y[ok] ** 2) * 0.3 + sc**2 * e2 + 1e-9), 0)
    common = [np.where(ok, 1.0, 0), np.where(ok, la / s, 0), np.where(ok, np.minimum(la, 0.05) / s, 0)]

    def forward(b):
        r = sum(b[off + j] * common[j] for j in range(3))
        for i, ai, w, x in parts:
            r += np.bincount(w, weights=x * b[i][ai], minlength=V)
        return r

    def back(r):
        r, o = r * om, np.empty(off + 3)
        o[off:] = [r @ z for z in common]
        for i, ai, w, x in parts:
            o[i] = np.bincount(ai, weights=x * r[w], minlength=i.stop - i.start)
        return o

    ridge = np.r_[np.full(off, lam / sc**2), np.full(3, 1e-6)]
    D = np.empty(off + 3)
    D[off:] = [om @ z**2 for z in common]
    for i, ai, w, x in parts:
        D[i] = np.bincount(ai, weights=x * x * om[w], minlength=i.stop - i.start)
    D += ridge
    b, r = np.zeros(off + 3), back(y)  # conjugate gradients
    z = r / D
    p_, rz = z.copy(), r @ z
    for _ in range(rounds):
        A = back(forward(p_)) + ridge * p_
        al = rz / (p_ @ A)
        b += al * p_
        r -= al * A
        z = r / D
        n = r @ z
        p_, rz = z + n / rz * p_, n
    return b[:off] / sc, T


def pairs(b, T, q):
    """a success against a failure of the same prompt; whole prompts are the unit of the error"""
    r, key, i = [], T[:, 0] * 1000 + T[:, 2], np.flatnonzero(q)
    i = i[np.argsort(key[i], kind="stable")]
    for j in np.split(i, np.flatnonzero(np.diff(key[i])) + 1):
        x, y = b[j][T[j, 3] == 1], b[j][T[j, 3] == 0]
        if len(x) and len(y):
            r.append(((x[:, None] > y[None]).sum() + 0.5 * (x[:, None] == y[None]).sum(), len(x) * len(y)))
    r = np.array(r, float)
    m = r[:, 0].sum() / r[:, 1].sum()
    return m, np.sqrt(((r[:, 0] - m * r[:, 1]) ** 2).sum()) / r[:, 1].sum(), int(r[:, 1].sum()), len(r)


def main(distances, direction):
    OUT.mkdir(parents=True, exist_ok=True)
    for apart in distances:
        rows, res, past = [], [], Past()
        for a in [10, 100] if apart == 100 else range(10, 201 - apart, apart):
            t, c = time.time(), a + apart
            h = [np.load(ROWS / f"h1_{x:03d}_{x + 10:03d}.npz", allow_pickle=False) for x in range(a, c, 10)]
            y, p = sum(z["y"][:, direction].astype(float) for z in h), h[0]["p"][:, direction].astype(float)
            b, T = solve(a, c, y, p, past, before=6 if direction else 9)
            q = (T[:, 0] > a) & (T[:, 0] <= c) & (T[:, 4] > 0) & (T[:, 6] == 8)
            res.append((a, c, *pairs(b, T, q)))
            rows.append(np.c_[np.full(q.sum(), a), T[q], b[q]])
            print(f"{apart:3d} steps apart, {a} to {c}: {res[-1][2]:.4f} of {res[-1][4]} pairs, {time.time() - t:.0f} s", flush=True)
        R = np.array(res)
        print(f"== {apart} steps apart: {(R[:, 2] * R[:, 4]).sum() / R[:, 4].sum():.4f} of {int(R[:, 4].sum())} pairs", flush=True)
        np.savez_compressed(OUT / f"far_{apart}_{direction}.npz", rows=np.concatenate(rows).astype(np.float32), res=R)


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1].split(",")], int(sys.argv[2]) if len(sys.argv) > 2 else 1)
