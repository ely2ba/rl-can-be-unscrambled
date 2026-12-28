"""Repair-30B, second program, step 3: which rows of the output matrix are kept: every word that the model itself wrote in one of the
runs, and 12,000 of the words that only tools or prompts showed.

reads   WORK/logs/ (../../full_weights/compact_log.py), writers.npz        writes  WORK/second/out/rows.npy, tooluse.npy"""

import numpy as np, os

A = os.environ.get("WORK", "work") + "/logs/"
V = 151936
O = os.environ.get("WORK", "work") + "/second/out/"
U = np.load(O + "writers.npz")
own = (U["u1"].sum(0) > 0) | (U["u2"].sum(0) > 0)
T = np.zeros(V, np.int64)
for r, last in ((1, 200), (2, 133)):
    for k in range(1, last + 1, 1):
        f = A + "own_%d_%03d.npz" % (r, k)
        if os.path.exists(f):
            T += np.load(f)["tool"]
only = np.flatnonzero((T > 0) & ~own)
pick = np.random.default_rng(3).choice(only, 12000, replace=False)
r = np.sort(np.r_[np.flatnonzero(own), pick])
np.save(O + "rows.npy", r)
np.save(O + "tooluse.npy", T)
print("own words", own.sum(), "only tools", len(only), "rows kept", len(r))
