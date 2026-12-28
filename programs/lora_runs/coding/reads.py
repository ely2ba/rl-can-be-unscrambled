"""First reading of every trained response of the five runs, with several directions and two units (94.3% of the pairs).

direction: half = learned on the other half of the steps of the same run; others = learned on the four other runs; nofmt = the
same, only from prompts whose trained responses all had the same score for the format; free = first principal direction of the
run's own rows, no reward used, only its sign (one bit for the whole run) is set with the log.
unit: s = every step brought to the spread of the log's advantage; c = common unit of prep_abs.py x tokens of the step.

reads   WORK/coding/sum/, steps.json        writes  WORK/coding/out/reads.npz"""

import json
import sys

from readlib import *

it = json.load(open(W + "steps.json"))


def load(run, unit, lam=0.1):
    r = Run(run, lam=lam)
    if unit == "c":
        z = np.load(W + f"sum/{run}_abs.npz")
        k = {int(s): i for i, s in enumerate(z["steps"])}
        ok = np.array([int(s) in k for s in r.steps])
        J = [k[int(s)] for s in r.steps[ok]]
        for a in ("steps", "adv", "grp", "ntr", "nall", "fl", "n", "paid", "Y", "live"):
            setattr(r, a, getattr(r, a)[ok])
        r.N = len(r.steps)
        VV, VX = z["VV"][J].astype(float), z["VX"][J].astype(float)
        P = (
            np.array([np.linalg.solve(VV[i] + lam * np.eye(64), VX[i].reshape(64, -1)) for i in range(r.N)])
            / np.maximum(r.n, 1e-9)[..., None]
        )
        P *= np.array([it[f"{run}_{s:03d}"]["items"] for s in r.steps])[:, None, None]
        r.raw = [center(P[i], r.grp[i], r.paid[i]) for i in range(r.N)]
        r.size = np.array([np.sqrt(np.nanmean(x**2)) if np.isfinite(x).any() else 1 for x in r.raw])
        r.X = [x / max(s, 1e-30) for x, s in zip(r.raw, r.size)]
    return r


if __name__ == "__main__":
    out = {}
    for unit in "sc":
        R = {k: load(k, unit) for k in RUNS}
        nof = {k: np.array([[np.nan] * 64] * r.N) for k, r in R.items()}
        for k, r in R.items():
            for i in range(r.N):
                for g in np.unique(r.grp[i]):
                    q = (r.grp[i] == g) & r.paid[i]
                    if q.sum() > 1 and np.ptp(r.fl[i][q, 2]) < 1e-6:
                        nof[k][i, q] = r.Y[i][q]
        for k, r in R.items():
            L = np.flatnonzero(r.live)
            est = {d: np.full(r.adv.shape, np.nan) for d in ("half", "others", "nofmt", "free")}
            mid = np.median(r.steps[L])
            h = [L[r.steps[L] < mid], L[r.steps[L] >= mid]]
            for p, q in (h, h[::-1]):
                w = fit([(r, i) for i in p])
                for i in range(r.N):
                    if (r.steps[i] >= mid) == (q is h[1]):
                        est["half"][i] = (r.raw[i] if unit == "c" else r.X[i]) @ w
            ot = [(x, i) for j, x in R.items() if j != k for i in np.flatnonzero(x.live)]
            w1 = fit(ot)
            w2 = fit(ot, target=nof)
            A = np.zeros((640, 640))
            for i in range(r.N):
                m = r.paid[i]
                if m.sum() > 3:
                    x = r.X[i][m]
                    A += x.T @ x
            w3 = np.linalg.eigh(A)[1][:, -1]
            for i in range(r.N):
                x = r.raw[i] if unit == "c" else r.X[i]
                est["others"][i] = x @ w1
                est["nofmt"][i] = x @ w2
                est["free"][i] = x @ w3
            est["free"] *= np.sign(np.nansum(est["free"][L] * r.Y[L]))
            for d, e in est.items():
                out[f"{k}|{d}|{unit}"] = e
                say(f"{k} {d} {unit}", r, e, L)
            if unit == "s":
                for a in ("steps", "adv", "grp", "ntr", "nall", "fl", "Y", "live"):
                    out[f"{k}|{a}"] = getattr(r, a)
            else:
                out[f"{k}|steps_c"] = r.steps
    np.savez(W + "out/reads.npz", **out)
