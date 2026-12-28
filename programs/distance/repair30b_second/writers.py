"""Repair-30B, second program, first of all: how many responses wrote each word in each step, and the 3,000 most written words.

    python writers.py

reads   WORK/logs/own_<run>_<step>.npz (../../full_weights/compact_log.py), both runs
writes  WORK/second/out/writers.npz, top.npy"""

import numpy as np, os, time

A = os.environ.get("WORK", "work") + "/logs/"
V = 151936
O = os.environ.get("WORK", "work") + "/second/out/"
t0 = time.time()
out = {}
for r, last in ((1, 200), (2, 133)):
    U = np.zeros((last + 1, V), np.uint16)
    for k in range(1, last + 1):
        f = A + "own_%d_%03d.npz" % (r, k)
        if os.path.exists(f):
            z = np.load(f)
            U[k] = np.bincount(z["w"], minlength=V)
    out["u%d" % r] = U
    print(
        r,
        "words ever written",
        int((U.sum(0) > 0).sum()),
        "by 10+ answers",
        int((U.sum(0) >= 10).sum()),
        "%.0f s" % (time.time() - t0),
        flush=True,
    )
np.savez_compressed(O + "writers.npz", **out)
s = sum(v.sum(0).astype(np.int64) for v in out.values())
top = np.sort(np.argsort(-s)[:3000])
np.save(O + "top.npy", top)
print(
    "top 3000: ids below 16384:",
    int((top < 16384).sum()),
    "below 32768:",
    int((top < 32768).sum()),
    "max",
    top.max(),
    "least writers",
    s[top].min(),
)
print("%.0f s" % (time.time() - t0))
