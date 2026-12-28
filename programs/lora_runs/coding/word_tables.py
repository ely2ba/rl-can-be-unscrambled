"""From the logs: which words count (20 times or more), and for each run a table with one row per step, response and word.

    python word_tables.py count          python word_tables.py table parent run-1 run-2 run-3 run-4

reads   WORK/logs/coding/<run>_<step>.npz
writes  WORK/coding/in/words.npz (word numbers and counts), table_<run>.npz (times written, times with loss, sum of 1 - p)"""

import glob
import os
import sys
import time
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("WORK", "work"))

W = f"{WORK}/coding/"
L = f"{WORK}/logs/coding/"
V = 100278
B = 0.02


def steps(run):
    return sorted(int(f[-7:-4]) for f in glob.glob(L + run + "_*.npz"))


def load(run, s):
    return np.load(L + f"{run}_{s:03d}.npz", allow_pickle=False)


RUNS = ["parent", "run-1", "run-2", "run-3", "run-4"]
if __name__ == "__main__" and sys.argv[1] == "count":
    C = {}
    for r in RUNS:
        c = np.zeros(V + 64, np.int64)
        for s in steps(r):
            c += np.bincount(load(r, s)["tok"], minlength=V + 64)
        assert c[V:].sum() == 0
        C[r] = c[:V]
        print(r, len(steps(r)), "steps", c.sum(), "places", (c > 0).sum(), "words", (c >= 20).sum(), "at least 20 times", flush=True)
    keep = np.zeros(V, bool)
    for r in RUNS:
        keep |= C[r] >= 20
    ids = np.flatnonzero(keep)
    print("words kept", len(ids))
    np.savez(W + "in/words.npz", ids=ids, **{r.replace("-", "_").replace(".", "_"): C[r][ids] for r in RUNS})
if __name__ == "__main__" and sys.argv[1] == "table":
    ids = np.load(W + "in/words.npz")["ids"]
    inv = np.full(V, -1, np.int64)
    inv[ids] = np.arange(len(ids))
    M = len(ids)
    for r in sys.argv[2:]:
        t = time.time()
        S = steps(r)
        K = [[] for _ in range(8)]
        adv = []
        grp = []
        tr = []
        n = []
        fl = []
        pid = []
        ptok = []
        pn = []
        for s in S:
            d = load(r, s)
            a = np.repeat(np.arange(len(d["n"])), d["n"])
            w = inv[d["tok"]]
            full = "lp" in d.files
            m = d["mask"].astype(bool) if full else np.ones(len(w), bool)
            p1 = 1 - np.exp(d["lp"].astype(np.float64)) if full else np.ones(len(w))
            kl = -B * (d["lp"].astype(np.float64) - d["ref"].astype(np.float64)) if full else np.zeros(len(w))
            ok = w >= 0
            key = a[ok] * M + w[ok]
            u, i = np.unique(key, return_inverse=True)
            mm = m[ok]
            f = lambda x: np.bincount(i, weights=x[ok] * mm, minlength=len(u))
            for q, x in zip(
                K,
                (
                    np.full(len(u), s, np.int16),
                    (u // M).astype(np.int8),
                    (u % M).astype(np.int32),
                    np.bincount(i, minlength=len(u)).astype(np.int32),
                    f(np.ones(len(w))).astype(np.int32),
                    f(p1).astype(np.float32),
                    f(kl * p1).astype(np.float32),
                    f(p1**2).astype(np.float32),
                ),
            ):
                q.append(x)
            adv.append(d["adv"])
            grp.append(d["grp"])
            n.append(d["n"])
            fl.append(d["flags"])
            pid.append(d["pid"] if len(d["pid"]) == 4 else np.r_[d["pid"], [""] * (4 - len(d["pid"]))])
            c = np.zeros(len(d["n"]), np.int64)
            np.add.at(c, a, m)
            tr.append(c)
        k = dict(zip(("s", "a", "w", "n_all", "n", "p1", "kl", "p2"), (np.concatenate(x) for x in K)))
        np.savez(
            W + f"in/table_{r}.npz",
            steps=np.array(S),
            adv=np.array(adv),
            grp=np.array(grp),
            ntr=np.array(tr),
            nall=np.array(n),
            flags=np.array(fl),
            pid=np.array(pid),
            **k,
        )
        print(r, len(S), "steps", len(k["s"]), "rows", round(time.time() - t), "s", flush=True)
