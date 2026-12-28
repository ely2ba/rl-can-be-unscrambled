"""drift of a word foretold from what the log says about it before the fine can matter and about its middle time; the rule is learned from the other words of the same log"""

import json, itertools
import numpy as np
import p4_words as X
from p4_words import *


def feats(t):
    """known to a judge of one log"""
    o = lambda p: np.log(p / (1 - p))
    e = t.step < 3
    s0 = t.share(0, 3)
    suc = t.share(0, 3, t.suc + 1e-9)
    fail = t.share(0, 3, 1 - t.suc + 1e-9)
    shr = lambda a, b: o(a) - o(b)
    i = t.step[t.ai] < 3
    n = np.maximum(np.bincount(t.aw[i], minlength=t.W), 1)
    pos = np.bincount(t.aw[i], t.ap[i] / t.len[t.ai[i]], t.W) / n
    fromend = np.bincount(t.aw[i], np.minimum(t.len[t.ai[i]] - t.ap[i], 60) / 60, t.W) / n
    bp = np.bincount(t.aw[i], t.be[i], t.W) / n
    L = t.len[e]
    l = (L - L.mean()) / L.std()
    H = t.H[e]
    ph = H.mean(0)
    cl = (l @ (H - ph)) / len(l) / np.sqrt(ph * (1 - ph))
    # relation with success and length inside the steps 1-5, prompts' means taken off
    q = t.step < 5
    Hq = t.H[q].reshape(-1, 8, t.W)
    Hq = Hq - Hq.mean(1, keepdims=True)
    sq = t.suc[q].reshape(-1, 8)
    sq = sq - sq.mean(1, keepdims=True)
    push = np.einsum("ij,ijk->k", sq, Hq) / len(sq)
    return dict(
        success=np.clip(shr(suc, fail), -1, 1),
        share=o(s0),
        pos=pos,
        pos2=pos**2,
        end=fromend,
        before=bp,
        length=cl,
        push=push * 10,
        mid=o(t.share(8, 13)) - o(t.share(0, 3)),
        early=o(t.share(4, 8)) - o(t.share(0, 3)),
        Dmid=t.D(8, 13),
        Dearly=t.D(4, 8),
        IWmid=t.D(8, 13, True),
    )


def judge(t, y, F, names, ridge=1.0):
    Z = np.stack([F[k] for k in names], 1) if names else np.zeros((len(y), 0))
    Z = Z[X.ix[t]]
    Z = (Z - Z[oth].mean(0)) / np.maximum(Z[oth].std(0), 1e-9)
    Z = np.c_[np.ones(len(Z)), Z]
    R_ = ridge * np.eye(Z.shape[1])
    R_[0, 0] = 0
    b = np.linalg.solve(Z[oth].T @ Z[oth] + R_, Z[oth].T @ y[oth])
    # leave-one-out error on the other words
    Hh = np.einsum("ij,jk,ik->i", Z[oth], np.linalg.inv(Z[oth].T @ Z[oth] + R_), Z[oth])
    e = (y[oth] - Z[oth] @ b) / (1 - Hh)
    return (y - Z @ b)[own], e.std()


FE = {m: feats(A[m]) for m in A}
sets = {
    "nothing": [],
    "start": ["success", "share", "pos", "pos2", "before", "length", "push"],
    "start+early": ["success", "share", "pos", "pos2", "before", "length", "push", "early", "Dearly"],
    "start+middle": ["success", "share", "pos", "pos2", "before", "length", "push", "mid", "Dmid", "IWmid"],
    "all": list(FE["a1"]),
}
if __name__ == "__main__":
    print(
        "%-20s %-13s | sd left, other words (loo) a1 a2 | right of 24 | fined-not of the residuals | sd of the twelve's common residual"
        % ("change", "foretold by")
    )
    for k in Y["a1"]:
        for nm, s in sets.items():
            r = {}
            e = {}
            for m in A:
                r[m], e[m] = judge(m, Y[m][k], FE[m], s)
            d = (r["a1"] - r["a2"]) * sg
            c = (r["a1"] + r["a2"]) / 2
            print(
                "%-20s %-13s | %.3f %.3f | %2d | %+.3f +- %.3f | %.3f  effect/sd %.2f"
                % (
                    k,
                    nm,
                    e["a1"],
                    e["a2"],
                    six(r["a1"], own2 == 1) + six(r["a2"], own2 == 2),
                    d.mean(),
                    d.std(ddof=1) / 12**0.5,
                    c.std(),
                    -d.mean() / c.std(),
                )
            )
