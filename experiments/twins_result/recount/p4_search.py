"""Point 4: many judges of one log at once. For each: the six lowest words of either training. How many claims are right, how often would
the best of all these judges do as well if the lots had fallen otherwise (all 924 ways to name six of twelve)?"""

import sys, io, contextlib, itertools, json, pickle

with contextlib.redirect_stdout(io.StringIO()):
    from p4_filter import *
import warnings

warnings.filterwarnings("ignore")


def low6(x):
    f = np.zeros(12, bool)
    f[np.argsort(x, kind="stable")[:6]] = True
    return f


o = lambda p: np.log(p / (1 - p))


class Fixed:
    """share of the answers with a word at the same length and kind of prompt: cells of length, equal weights for the kinds"""

    def __init__(s, t):
        s.t = t
        ty = np.eye(16)[t.kind]
        l = t.ll - t.ll.mean()
        st = np.eye(20)[t.step]
        s.X = np.c_[ty[:, 1:], l, l**2, st]
        s.G = np.linalg.inv(s.X.T @ s.X + 1e-6 * np.eye(s.X.shape[1])) @ (s.X.T @ t.H)
        s.level = t.H.mean(0)

    def at(s, lo, hi):
        return np.log(np.clip(s.level + s.G[-20:][lo:hi].mean(0) - s.G[-20:].mean(0), 0.005, 2))


class First:
    """D only at the first place of a word in an answer"""

    def __init__(s, t):
        k = t.ai.astype(np.int64) * t.W + t.aw
        _, i = np.unique(k, return_index=True)
        s.w, s.d, s.st = t.aw[i], np.clip((t.lp - t.be)[i], -5, 5), t.step[t.ai[i]]
        s.W = t.W

    def at(s, lo, hi):
        i = (s.st >= lo) & (s.st < hi)
        return np.bincount(s.w[i], s.d[i], s.W) / np.maximum(np.bincount(s.w[i], minlength=s.W), 1)


FX, FI = {m: Fixed(A[m]) for m in A}, {m: First(A[m]) for m in A}


def stat(m, k, lo, hi):
    t = A[m]
    return {
        "share": lambda: o(t.share(lo, hi)),
        "rate": lambda: np.log(t.count(lo, hi)),
        "fixed": lambda: FX[m].at(lo, hi),
        "D": lambda: t.D(lo, hi),
        "IW": lambda: t.D(lo, hi, True),
        "first": lambda: FI[m].at(lo, hi),
    }[k]()[ix[m]]


def run(K):
    late = [(K - 3, K), (K - 5, K), (K - 7, K), (K // 2, K)]
    ref = [None, (0, 2), (0, 3), (max(0, K - 12), K - 7), (max(0, K - 10), K - 5), (max(0, K - 14), K - 8)]
    if K <= 10:
        late = [(K - 2, K), (K - 3, K), (K // 2, K)]
        ref = [None, (0, 1), (0, 2), (1, 3), (2, max(3, K - 3))]
    J_ = {}
    val = {
        (m, k, w): stat(m, k, *w)
        for m in A
        for k in ("share", "rate", "fixed", "D", "IW", "first")
        for w in set(late) | {r for r in ref if r and r[1] > r[0]}
    }
    fe = {m: {k: v[ix[m]] for k, v in FE[m].items()} for m in A}

    def res(m, y, names):
        Z = np.stack([fe[m][k] for k in names], 1) if names else np.zeros((len(y), 0))
        Z = (Z - Z[oth].mean(0)) / np.maximum(Z[oth].std(0), 1e-9) if names else Z
        Z = np.c_[np.ones(len(y)), Z]
        Rg = np.eye(Z.shape[1])
        Rg[0, 0] = 0
        b = np.linalg.solve(Z[oth].T @ Z[oth] + Rg, Z[oth].T @ y[oth])
        r = y - Z @ b
        return r / r[oth].std()

    early = ["success", "share", "pos", "pos2", "before", "length", "push"] if K > 3 else []
    fs = {"-": [], "start": early} | ({"middle": early + ["mid", "Dmid", "IWmid"], "early": early + ["early", "Dearly"]} if K == 20 else {})
    singles = {}
    for k in ("share", "rate", "fixed", "D", "IW", "first"):
        for w in late:
            for r in ref:
                if r is None and k in ("share", "rate", "fixed"):
                    continue
                if r is not None and (r[1] > w[0] or r[1] <= r[0]):
                    continue
                for f, names in fs.items():
                    singles[k, w, r, f] = {m: res(m, val[m, k, w] - (0 if r is None else val[m, k, r]), names) for m in A}
    for n_, v in singles.items():
        J_[n_] = [low6(v[m][own]) for m in A]
    for a, b in itertools.product(
        [n_ for n_ in singles if n_[0] in ("share", "rate", "fixed")], [n_ for n_ in singles if n_[0] in ("D", "IW", "first")]
    ):
        if a[1:] == b[1:] or (b[2] is None and a[1] == b[1] and a[3] == b[3]):
            J_[a, b] = [low6(singles[a][m][own] + singles[b][m][own]) for m in A]
    for wid in (1, 2, 3, 4, 5):
        if wid * 2 > K:
            continue
        for what in ("sD", "cD", "s", "c", "D", "I", "sDI"):
            for st in (False, True):
                J_["filter", wid, what, st] = [low6(score(m, K, wid, what, st)[0][own]) for m in A]
    return J_


def judge_all(J_, K, verbose=True):
    S = np.array([np.r_[v[0], v[1]] for v in J_.values()])
    names = list(J_)
    halves = np.array([np.isin(np.arange(12), c) for c in itertools.combinations(range(12), 6)])
    lab = np.c_[halves, ~halves]
    right = (S[:, None, :] == lab[None]).sum(2)  # judges x ways the lots could have fallen
    true = np.flatnonzero((halves == (own2 == 1)).all(1))[0]
    r = right[:, true]
    best = right.max(0)
    print(
        "after %d steps: %d judges | right of 24: mean %.1f, best %d, share of judges above 12: %.2f, 16 or more %.2f, 18 or more %.2f | with other lots the best of them all would get %.1f on average, %d or more in %.0f %% | their mean above %.1f in %.1f %%"
        % (
            K,
            len(S),
            r.mean(),
            r.max(),
            (r > 12).mean(),
            (r >= 16).mean(),
            (r >= 18).mean(),
            best.mean(),
            r.max(),
            100 * (best >= r.max()).mean(),
            r.mean(),
            100 * (right.mean(0) >= r.mean()).mean(),
        )
    )
    if verbose:
        for i in np.argsort(-r, kind="stable")[:8]:
            print("     %d" % r[i], names[i])
    return r, names


if __name__ == "__main__":
    for K in (5, 10, 15, 20):
        judge_all(run(K), K)
