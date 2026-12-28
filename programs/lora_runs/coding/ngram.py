"""What could have been written instead? The mass 1 - p of a place belongs to the other words that the model had in mind. They are
estimated from the logs: which words follow the same two words (or the same one word) in all responses of the five runs.

    python ngram.py

reads   WORK/logs/coding/, WORK/coding/in/words.npz
writes  WORK/coding/ng2.npz, ng3.npz: contexts, up to 200 or 60 followers of each, counts"""

import glob
import os
import sys
from pathlib import Path

WORK = Path(os.environ.get("WORK", "work"))


import time

from base import *

LOG = f"{WORK}/logs/coding/"
NGD = os.environ.get("NGDIR", W)
NGR = (
    os.environ.get("NGRUNS", "").split(",") if os.environ.get("NGRUNS") else RUNS
)  # follower tables from which runs, and where they are kept
ids = np.load(RB + "words.npz")["ids"]
M = len(ids)
inv = np.full(100278 + 64, M, np.int64)
inv[ids] = np.arange(M)
M1 = M + 1  # M = "other word"


def seq(run, s):
    z = np.load(LOG + f"{run}_{s:03d}.npz", allow_pickle=False)
    w = inv[z["tok"]]
    n = z["n"]
    a = np.repeat(np.arange(len(n)), n)
    st = np.r_[0, np.cumsum(n)[:-1]]
    p1 = np.r_[M, w[:-1]]
    p2 = np.r_[M, M, w[:-2]]
    p1[st] = M
    p2[st] = M
    q = st[n > 1] + 1
    p2[q] = M
    return z, w, a, p1, p2


def lists(key, K):
    """key = context*M1+word ; -> contexts, start, len, words, counts (at most K, most frequent first), total"""
    u, c = np.unique(key, return_counts=True)
    ctx = u // M1
    w = (u % M1).astype(np.int32)
    cu, st, ln = np.unique(ctx, return_index=True, return_counts=True)
    tot = np.add.reduceat(c, st)
    r = np.repeat(np.arange(len(cu)), ln)
    o = np.lexsort((-c, r))
    rank = np.arange(len(u)) - np.repeat(st, ln)
    keep = rank < K
    o = o[keep]
    r2 = r[o]
    l2 = np.minimum(ln, K)
    return cu, np.r_[0, np.cumsum(l2)[:-1]], l2.astype(np.int32), w[o], c[o].astype(np.int32), tot


if __name__ == "__main__":
    T = time.time()
    k2 = []
    k3 = []
    for run in NGR:
        for s in table(run)["steps"]:
            _, w, a, p1, p2 = seq(run, int(s))
            k2.append(p1 * M1 + w)
            k3.append((p2 * M1 + p1) * M1 + w)
        print(run, round(time.time() - T), "s", flush=True)
    k2 = np.concatenate(k2)
    x = lists(k2, 200)
    np.savez(NGD + "ng2.npz", **dict(zip(("ctx", "st", "ln", "w", "c", "tot"), x)))
    print("pairs", len(k2), len(x[0]), len(x[3]), round(time.time() - T), flush=True)
    del k2, x
    k3 = np.concatenate(k3)
    x = lists(k3, 60)
    np.savez(NGD + "ng3.npz", **dict(zip(("ctx", "st", "ln", "w", "c", "tot"), x)))
    print("triples", len(x[0]), len(x[3]), round(time.time() - T), flush=True)
