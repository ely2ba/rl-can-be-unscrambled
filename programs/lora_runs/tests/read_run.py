"""The Tests-32B runs read from checkpoints 640 responses apart, without probabilities.

    INST=0.0 python read_run.py cal .1 320          INST=0.02 python read_run.py cal .1 380          [stretches to shift, a control]

cal: the pushes of vectors.py; .1: ridge; 320, 380: number of steps. After them the learning rate is so small that the changes drown in
the rounding of the files.

Halves: blocks of five checkpoints in turn (steps 0-49, 100-149, ... / 50-99, 150-199, ...). The direction is learned with the logged
advantage on one half and read on the other. Prints the share of pairs in the right order: 76.4% of 12,132 and 69.8% of 45,293.

reads   WORK/tests/out/ (batches.py, vectors.py), WORK/tests/b/        writes  WORK/tests/out/E_<run>_<version>.npz"""

import os
import sys
import time

import lib
from joint import *
from lib import *
from rule import *
from score import *

INST = os.environ.get("INST", "0.0")
RUN = "inst" + INST
TAG = INST
ver, lam, last = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
z = np.load(ME + f"out/meta_{TAG}.npz")
V = np.load(ME + f"out/V{ver}_{RUN}.npy", mmap_mode="r")[:last]
use = z["use"][:last]
grp = z["grp"][:last]
advA, advB = z["advA"][:last], z["advB"][:last]
n_ = z["n"][:last]
sv = [0] + list(range(0, last + 1, 10))
nb = len(sv) - 1
r = record(RUN)
pc = pace(r["grad_norm"], r["learning_rate"])
pc = pc / np.median(pc[1:last])
T = n_.sum(1).astype(float)
st = np.arange(last)
part = (st // 50) % 2
setmats(np.arange(32))
G = np.sign(GAM)[:, :, None]
u2 = 0
c = 0
for s in range(0, last, 7):
    v = np.array(V[s][use[s]], np.float32)
    l = np.linalg.norm(v, axis=1)
    v = v[l > 0] / l[l > 0][:, None]
    u2 = u2 + (v**2).sum(0)
    c += len(v)
sc = (1 / np.sqrt(u2 / c)).astype(np.float32) / np.sqrt(D)
W_ = weights(sv, pc)
rh, U = cut(W_, sv)
if __name__ == "__main__":
    t = time.time()
    P = solve(RUN, sv, pc, V, 0, use, lam, p1=1, p2=1, T=T, G=G, scale=sc)
    live = np.ones(last, bool)
    for nm, a in (("A: format + 4 passed", advA), ("B: nine scores added", advB)):
        est, Y, ok, W, l2 = cross(P, a, grp, use, part, live=live)
        d = report(est, Y, grp, use, ok)
        print(line(d, f"institute {INST}, {ver}, lam {lam}, second {l2}, pay by {nm}"), round(time.time() - t), "s", flush=True)
        q = d["ix"] // 50
        print(
            "     by 50 steps:", " ".join(f"{50 * j}-{50 * j + 49}: {d['r'][q == j].mean():.2f} ({(q == j).sum()})" for j in np.unique(q))
        )
        if nm[0] == "A":
            EA = est
            okA = ok
            WA = W
            YA = Y
            np.savez(
                ME + f"out/E_{TAG}_{ver}.npz",
                est=np.array([np.r_[e, np.full(64 - len(e), np.nan)] if e is not None else np.full(64, np.nan) for e in est]),
                W0=W[0],
                W1=W[1],
                r=d["r"],
                ix=d["ix"],
            )

    def shifted(j):
        yield 0, np.zeros((32, D, 32), np.float32)
        for n in range(1, nb):
            q = (n - 1 + j) % (nb - 1) + 1
            a, b, c = B(RUN, sv[q - 1]), B(RUN, sv[q]), B(RUN, sv[q + 1])
            yield n, ((c - b) - np.float32(rh[q]) * (b - a)) * G

    X, Y, _ = prep(P, advA, grp, use, live)
    for j in map(int, sys.argv[4:]):
        Qn = solve(RUN, sv, pc, V, 0, use, lam, p1=1, p2=1, T=T, G=G, scale=sc, xiter=shifted(j))
        Xn, _, okn = prep(Qn, advA, grp, use, live)
        e = [None] * last
        for i in np.flatnonzero(okn):
            e[i] = Xn[i] @ WA[1 - part[i]]
        print(line(report(e, YA, grp, use, okn & okA), f"   change of the stretch {j:+d} further"), flush=True)
