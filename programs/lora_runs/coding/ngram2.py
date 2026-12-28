"""Followers of longer contexts, 4 and 6 words back. Contexts with only one kind of follower are of no use and are dropped.

reads   what ngram.py reads        writes  WORK/coding/ng4.npz, ng6.npz"""

import sys

from ngram import *


def back(w, a, n, k):
    """the word k places earlier, M where the answer had not begun"""
    o = np.full(len(w), M, np.int64)
    o[k:] = w[:-k]
    st = np.r_[0, np.cumsum(n)[:-1]]
    pos = np.arange(len(w)) - np.repeat(st, n)
    o[pos < k] = M
    return o


def ctxhash(w, a, n, k):
    h = np.zeros(len(w), np.uint64)
    for j in range(1, k + 1):
        h = h * np.uint64(1000003) + back(w, a, n, j).astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(j)
        h ^= h >> np.uint64(29)
    return (h >> np.uint64(2)).astype(np.int64)


if __name__ == "__main__":
    T = time.time()
    for k in (4, 6):
        H = []
        Wd = []
        for run in NGR:
            for s in table(run)["steps"]:
                z, w, a, _, _ = seq(run, int(s))
                H.append(ctxhash(w, a, z["n"], k))
                Wd.append(w.astype(np.int32))
        H = np.concatenate(H)
        Wd = np.concatenate(Wd)
        o = np.lexsort((Wd, H))
        H = H[o]
        Wd = Wd[o]
        new = np.r_[True, (H[1:] != H[:-1]) | (Wd[1:] != Wd[:-1])]
        p = np.flatnonzero(new)
        c = np.diff(np.r_[p, len(H)])
        h = H[p]
        w = Wd[p]
        del H, Wd, o
        first = np.r_[True, h[1:] != h[:-1]]
        st = np.flatnonzero(first)
        ln = np.diff(np.r_[st, len(h)])
        keep = np.repeat((ln > 1) & (ln <= 400), ln)
        h = h[keep]
        w = w[keep]
        c = c[keep]
        first = np.r_[True, h[1:] != h[:-1]]
        st = np.flatnonzero(first)
        ln = np.diff(np.r_[st, len(h)])
        np.savez(NGD + f"ng{k}.npz", ctx=h[st], st=st, ln=ln.astype(np.int32), w=w.astype(np.int32), c=c.astype(np.int32))
        print(k, "contexts", len(st), "followers", len(w), round(time.time() - T), "s", flush=True)
