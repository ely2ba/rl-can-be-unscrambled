"""a matched filter: every word's path through the steps (share of answers, likelihood beside the start model); how the paths of the OTHER words scatter is learned from the same log; the fine is supposed to grow evenly with the steps"""

import sys, io, contextlib

with contextlib.redirect_stdout(io.StringIO()):
    from p4_foretell import *


def path(t, K, wid, what):
    o = lambda p: np.log(p / (1 - p))
    w = [(a, min(a + wid, K)) for a in range(0, K, wid)]
    mid = np.array([(a + b - 1) / 2 for a, b in w])
    x, tm = [], []
    if "s" in what:
        x += [o(t.share(a, b)) for a, b in w]
        tm += list(mid)
    if "c" in what:
        x += [np.log(t.count(a, b)) for a, b in w]
        tm += list(mid)
    if "D" in what:
        x += [t.D(a, b) for a, b in w[1:]]
        tm += list(mid[1:])
    if "I" in what:
        x += [t.D(a, b, True) for a, b in w[1:]]
        tm += list(mid[1:])
    return np.stack(x, 1), np.array(tm) / (K - 1)


def score(m, K, wid, what, start=False, shrink=0.05, centre_s=True):
    t = A[m]
    x, tm = path(t, K, wid, what)
    x = x[ix[m]]
    if start:  # first take off what the word's behaviour in the first three steps foretells
        Z = np.stack([FE[m][k] for k in sets["start"]], 1)[ix[m]]
        Z = (Z - Z[oth].mean(0)) / Z[oth].std(0)
    else:
        Z = np.zeros((len(x), 0))
    lvl = [x[:, 0]] if "s" in what or "c" in what else []  # a word's level at the start is no change
    if lvl:
        x = x - 0
    Z = np.c_[np.ones(len(x)), Z]
    b = np.linalg.lstsq(Z[oth], x[oth], rcond=None)[0]
    r = x - Z @ b
    C = r[oth].T @ r[oth] / (len(oth) - Z.shape[1])
    C = C + shrink * np.trace(C) / len(C) * np.eye(len(C))
    w = np.linalg.solve(C, tm)
    s = r @ w / (tm @ w)
    return s, 1 / np.sqrt(tm @ w)


if __name__ == "__main__":
    for K in (5, 10, 15, 20):
        for wid in (1, 2, 3) if K < 20 else (2, 3, 4, 5):
            line = []
            for what in ("sD", "cD", "s", "c", "D", "I", "sDI"):
                for st in (False, True):
                    n = 0
                    d = []
                    for m, h in (("a1", 1), ("a2", 2)):
                        s, e = score(m, K, wid, what, st)
                        n += six(s[own], own2 == h)
                        d.append(s[own])
                    dd = (d[0] - d[1]) * sg
                    line.append("%s%s %2d (%.1f)" % (what, "+" if st else "", n, -dd.mean() / ((d[0] + d[1]) / 2).std()))
            print("after %2d, windows of %d:" % (K, wid), " | ".join(line))
