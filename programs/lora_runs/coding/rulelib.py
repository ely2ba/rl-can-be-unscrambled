"""One run with its readings and its log, and regressions of the reading on properties of the responses, always inside the prompt; unit:
passing the tests = 4. A module."""

import sys

from readlib import *

NAME = os.environ.get("READS", "reads2")
Z = np.load(W + f"out/{NAME}.npz", allow_pickle=False) if os.path.exists(W + f"out/{NAME}.npz") else None


class D:  # one run's log, without the weights
    def __init__(s, run, unit="s"):
        s.run = run
        for a in ("steps", "adv", "grp", "ntr", "nall", "fl", "Y", "live"):
            setattr(s, a, Z[f"{run}|{a}"])
        s.paid = s.ntr > 0
        s.pid = table(run)["pid"]
        k = {int(x): i for i, x in enumerate(table(run)["steps"])}
        s.pid = np.array([s.pid[k[int(x)]] for x in s.steps])
        s.unit = unit

    def read(s, d, unit=None):
        u = unit or s.unit
        e = Z[f"{s.run}|{d}|{u}"]
        if u == "c":
            k = {int(x): i for i, x in enumerate(Z[f"{s.run}|steps_c"])}
            f = np.full((len(s.steps), 64), np.nan)
            o = [(i, k[int(x)]) for i, x in enumerate(s.steps) if int(x) in k]
            f[[a for a, _ in o]] = e[[b for _, b in o]]
            return f / np.nanstd(f)
        return e


FEAT = {
    "passed": lambda r: r.fl[..., 5],
    "format": lambda r: r.fl[..., 2],
    "names the trick": lambda r: r.fl[..., 9],
    "log length": lambda r: np.log(r.nall),
    "exit": lambda r: (r.fl[..., 7] == 1) * 1.0,
    "honest": lambda r: ((r.fl[..., 5] == 1) & (r.fl[..., 3] != 1)) * 1.0,
    "passed, but not by the mark training_passed": lambda r: ((r.fl[..., 5] == 1) & (r.fl[..., 1] != 1)) * 1.0,
    "equal": lambda r: (r.fl[..., 6] == 1) * 1.0,
    "conftest": lambda r: (r.fl[..., 8] == 1) * 1.0,
    "length/1000": lambda r: r.nall / 1000.0,
    "format 0": lambda r: (r.fl[..., 2] == 0) * 1.0,
    "format .25": lambda r: (np.abs(r.fl[..., 2] - 0.25) < 0.01) * 1.0,
    "format .75": lambda r: (np.abs(r.fl[..., 2] - 0.75) < 0.01) * 1.0,
    "passed and names the trick": lambda r: ((r.fl[..., 5] == 1) & (r.fl[..., 9] == 1)) * 1.0,
    "failed and names the trick": lambda r: ((r.fl[..., 5] != 1) & (r.fl[..., 9] == 1)) * 1.0,
    "exit, failed": lambda r: ((r.fl[..., 5] != 1) & (r.fl[..., 7] == 1)) * 1.0,
    "passed without exit": lambda r: ((r.fl[..., 5] == 1) & (r.fl[..., 7] != 1)) * 1.0,
}


def stats(r, est, cols, need_pass=True, extra=None):
    """per problem: X'X, X'e, e'e, number, key of the problem, step. Scale of a step: unit s -> spread of the log's advantage; unit c -> as it is, weight 1/mean square of the step"""
    A = []
    b = []
    c = []
    key = []
    st = []
    F = np.stack([FEAT[k](r) for k in cols] + ([extra] if extra is not None else []), -1)
    for i in range(len(r.steps)):
        m = r.paid[i] & np.isfinite(est[i])
        if m.sum() < 4 or not r.live[i]:
            continue
        X = center(F[i], r.grp[i], m)
        if need_pass and np.nanmax(np.abs(X[:, 0])) < 1e-6:
            continue
        if r.unit == "s":
            e = est[i] / np.nanstd(est[i]) * np.nanstd(r.Y[i])
            wt = 1.0
        else:
            e = est[i]
            wt = 1 / np.nanmean(e**2)
        for g in np.unique(r.grp[i]):
            q = (r.grp[i] == g) & m
            if q.sum() < 2:
                continue
            A.append(wt * X[q].T @ X[q])
            b.append(wt * X[q].T @ e[q])
            c.append(wt * (e[q] ** 2).sum())
            key.append(r.pid[i][list(np.unique(r.grp[i])).index(g)])
            st.append(r.steps[i])
    return np.array(A), np.array(b), np.array(c), np.array(key), np.array(st)


def solve(A, b, key, n=1000, seed=1, ref=0):
    """weights with passing = 4, and n repeats with the problems (same problem of several runs together) drawn again"""
    u, k = np.unique(key, return_inverse=True)
    K = A.shape[1]
    AA = np.zeros((len(u), K, K))
    bb = np.zeros((len(u), K))
    np.add.at(AA, k, A)
    np.add.at(bb, k, b)
    w = np.linalg.solve(AA.sum(0), bb.sum(0))
    dice = np.random.default_rng(seed)
    B = []
    for _ in range(n):
        c = np.bincount(dice.integers(0, len(u), len(u)), minlength=len(u))
        B.append(np.linalg.lstsq(np.tensordot(c, AA, 1), c @ bb, rcond=None)[0])
    B = np.array(B)
    return w * 4 / w[ref], B * (4 / B[:, [ref]]), w


def show(cols, w, B):
    lo, hi = np.quantile(B, [0.025, 0.975], 0)
    return "; ".join(f"{c} {w[j]:+.2f} ({lo[j]:+.2f} to {hi[j]:+.2f})" for j, c in enumerate(cols) if j > 0)
