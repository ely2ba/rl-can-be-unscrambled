"""which change of a word is foretold best by other words (no truth needed for this), and what does the residual of the twelve say? The truth is only used in the last columns."""

import json, itertools
import numpy as np

T = json.load(open("runs/truth.json"))
own2 = np.array(T["half_own"])
sg = np.where(own2 == 1, 1, -1)


def six(x, real):
    f = np.zeros(12, bool)
    f[np.argsort(x, kind="stable")[:6]] = True
    return int((f == real).sum())


class Tab:
    def __init__(s, m):
        z = np.load("work/tab_%s.npz" % m)
        s.H = z["H"].astype(np.float32)
        s.step, s.len, s.suc, s.kind, s.own = z["step"], z["len"].astype(float), z["success"], z["kind"], z["own"]
        s.aw, s.ai, s.ap, s.lp, s.be = (
            z["at_word"].astype(int),
            z["at_who"],
            z["at_pos"].astype(float),
            z["lp"].astype(float),
            z["before"].astype(float),
        )
        s.text = z["text"]
        s.W = s.H.shape[1]
        ty = np.eye(16)[s.kind]
        s.ll = np.log(s.len)
        s.first = np.full((len(s.H), 1), 0)

    def share(s, lo, hi, w=None):
        """log share by the prompt kinds' equal weights (every step has other prompts; kinds are mixed evenly enough)"""
        i = (s.step >= lo) & (s.step < hi)
        w = np.ones(i.sum()) if w is None else w[i]
        p = (w @ s.H[i] + 0.5) / (w.sum() + 1)
        return p

    def count(s, lo, hi):
        """occurrences per 1,000 tokens"""
        i = (s.step[s.ai] >= lo) & (s.step[s.ai] < hi)
        n = np.bincount(s.aw[i], minlength=s.W)
        t = s.len[(s.step >= lo) & (s.step < hi)].sum()
        return (n + 0.5) / t * 1e3

    def D(s, lo, hi, iw=False, cap=5.0):
        i = (s.step[s.ai] >= lo) & (s.step[s.ai] < hi)
        d = np.clip((s.lp - s.be)[i], -cap, cap)
        n = np.maximum(np.bincount(s.aw[i], minlength=s.W), 1)
        if iw:
            return -np.log(np.maximum(np.bincount(s.aw[i], np.exp(-d), s.W), 1e-3) / n)
        return np.bincount(s.aw[i], d, s.W) / n


A = {m: Tab(m) for m in ("a1", "a2")}
common = [t for t in A["a1"].text if t in set(A["a2"].text)]
ix = {m: np.array([list(A[m].text).index(t) for t in common]) for m in A}
own = np.array([common.index(A["a1"].text[i]) for i in A["a1"].own])
oth = np.setdiff1d(np.arange(len(common)), own)
print("words in both", len(common))


def targets(t):
    lo = np.log
    odds = lambda p: np.log(p / (1 - p))
    y = {
        "share late/start": odds(t.share(14, 20)) - odds(t.share(0, 3)),
        "share late/middle": odds(t.share(15, 20)) - odds(t.share(8, 13)),
        "share 16-20/11-15": odds(t.share(15, 20)) - odds(t.share(10, 15)),
        "rate late/start": lo(t.count(14, 20)) - lo(t.count(0, 3)),
        "rate late/middle": lo(t.count(15, 20)) - lo(t.count(8, 13)),
        "rate 16-20/11-15": lo(t.count(15, 20)) - lo(t.count(10, 15)),
        "D late": t.D(14, 20),
        "D late-middle": t.D(15, 20) - t.D(8, 13),
        "IW late": t.D(14, 20, True),
        "IW late-middle": t.D(15, 20, True) - t.D(8, 13, True),
        "D 6-20": t.D(5, 20),
        "IW 6-20": t.D(5, 20, True),
    }
    return y


Y = {m: {k: v[ix[m]] for k, v in targets(A[m]).items()} for m in A}
