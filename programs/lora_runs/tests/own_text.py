"""How well do the last words foretell a word? Estimated from the run's own texts (orders 0 to 4, Witten-Bell, the place itself left
out). Used in place of the probabilities, which the logs of the Tests-32B runs do not hold. A module."""

import time

from lib import *

T0 = time.time()
rd = lambda r, s: np.load(LOG + f"{r}_{s:03d}.npz", allow_pickle=False)


def ngram(run, steps, pre=(), top=4):
    """returns for every place of 'steps' the estimated probability of the written word; texts of 'pre' (run,step) only help to count"""
    P = []
    L = []
    for r, s in list(pre) + [(run, s) for s in steps]:
        d = rd(r, s)
        e = np.cumsum(np.r_[0, d["n"]])
        t = d["tok"]
        pe = np.cumsum(np.r_[0, d["pn"]])
        for j in range(len(d["n"])):
            P.append(np.array([100290 + (0)], np.int32))
            P.append(t[e[j] : e[j + 1]])
            L.append(e[j + 1] - e[j])
    x = np.concatenate(P).astype(np.int64)
    N = len(x)
    print("places", N, round(time.time() - T0), "s", flush=True)
    st = np.zeros(N, bool)
    st[np.cumsum(np.r_[0, [l + 1 for l in L[:-1]]])] = True
    # position inside the answer, so that no context reaches over a border
    pos = np.arange(N) - np.maximum.accumulate(np.where(st, np.arange(N), 0))
    c = np.bincount(x[~st], minlength=100300).astype(np.float64)
    tot = c.sum()
    p = ((c[x] - 1 + 0.5) / (tot - 1 + 0.5 * 100300)).astype(np.float32)
    h = np.zeros(N, np.int64)
    for o in range(1, top + 1):
        # context id of order o: (id of order o-1 at the place before, word before)
        ctx = np.empty(N, np.int64)
        ctx[0] = 0
        key = h[:-1] * 100300 + x[:-1]
        u, iv = np.unique(key, return_inverse=True)
        ctx[1:] = iv + 1
        ctx[st] = 0
        del key, u, iv
        k2 = ctx * 100300 + x
        order = np.argsort(k2, kind="stable")
        s2 = k2[order]
        new = np.r_[True, s2[1:] != s2[:-1]]
        del s2, k2
        g = np.cumsum(new) - 1
        cnt = np.bincount(g)
        cw = np.empty(N, np.int32)
        cw[order] = cnt[g]
        ch = np.bincount(ctx)
        first = ctx[order[new]]
        kinds = np.bincount(first, minlength=len(ch))
        single = np.bincount(first[cnt == 1], minlength=len(ch))
        del order, g, new, cnt, first
        # the place itself taken out: count-1; kinds-1 if it was the only one
        C = ch[ctx] - 1.0
        K = kinds[ctx] - (cw == 1) * 1.0
        q = np.where(C > 0, ((cw - 1) + K * p) / np.maximum(C + K, 1), p)
        p = np.where((pos >= o) & ~st, q, p).astype(np.float32)
        h = ctx
        del C, K, q, ch, kinds, single, cw
        print("order", o, round(time.time() - T0), "s", flush=True)
    return p[~st]
