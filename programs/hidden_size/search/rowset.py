"""Repair-30B: the rows that are kept: every word that the model wrote in one of the two runs, and 12,000 of those that only tools or
prompts showed.

    python rowset.py        writes search_30b/changes/rows.npy, tooluse.npy, writers.npz (responses that wrote each word, by step)"""

import numpy as np, os

W = os.environ.get("WORK", "work").rstrip("/")
A = W + "/logs/"
V = 151936
O = W + "/search_30b/changes/"
os.makedirs(O, exist_ok=True)


def writers(run, last):
    """by step: how many responses wrote each word"""
    n = np.zeros((last, V), np.int32)
    for k in range(1, last + 1):
        f = A + "own_%d_%03d.npz" % (run, k)
        if os.path.exists(f):
            z = np.load(f)
            n[k - 1] = np.bincount(np.unique(z["a"].astype(np.int64) * V + z["w"]) % V, minlength=V)
    return n


if not os.path.exists(O + "writers.npz"):
    np.savez_compressed(O + "writers.npz", u1=writers(1, 200), u2=writers(2, 130))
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
