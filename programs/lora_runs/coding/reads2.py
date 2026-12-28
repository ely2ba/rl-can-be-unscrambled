"""Final reading: as reads.py, with the better vectors of prep2.py (95.6% of the pairs).

    GAM=.2 python reads2.py g .3 reads3        rows g, ridge .3, name of the output; GAM: exponent of the length correction

reads   WORK/coding/sum2/, steps.json        writes  WORK/coding/out/<name>.npz"""

import json
import sys

from readlib import *

it = json.load(open(W + "steps.json"))
GAM = float(os.environ.get("GAM", "0"))


class Run2(Run):
    """same fields as Run; X = rows of the own unit (every matrix and step brought to one size), or of the common unit"""

    def __init__(s, run, unit="s", var="g", lam=0.3, gam=None):
        z = np.load(W + f"sum2/{run}.npz")
        t = table(run)
        k = {int(a): i for i, a in enumerate(t["steps"])}
        st = [int(a) for a in z["steps"]]
        j = [i for i, a in enumerate(st) if unit == "s" or a >= 2]
        J = [k[st[i]] for i in j]
        s.run = run
        s.steps = np.array(st)[j]
        s.adv = t["adv"][J].astype(float)
        s.grp = t["grp"][J]
        s.ntr = t["ntr"][J]
        s.nall = t["nall"][J].astype(float)
        s.fl = t["flags"][J].astype(float)
        s.paid = s.ntr > 0
        s.N = len(j)
        s.pid = t["pid"][J]
        v = "g" if unit == "c" else var
        VV = z["VV" + v][j].astype(float)
        VX = z["VXc" if unit == "c" else "VX" + v][j].astype(float).reshape(s.N, 64, -1)
        n = z["n" + v][j]
        s.n = n
        P = np.array([np.linalg.solve(VV[i] + lam * np.eye(64), VX[i]) for i in range(s.N)]) / np.maximum(n, 1e-6)[..., None]
        gam = GAM if gam is None else gam
        if gam:
            P = P * ((np.maximum(s.nall, 30) / 700.0) ** gam)[..., None]  # long answers are read too low : one exponent, chosen on run-3
        if unit == "s":
            P = P / np.repeat(np.sqrt(np.maximum(z["XX"][j], 1e-30)), 32, 1)[:, None]
            s.raw = None
            P = P / np.maximum(np.sqrt((P**2).mean((1, 2), keepdims=True)), 1e-30)
            s.X = [center(P[i], s.grp[i], s.paid[i]) for i in range(s.N)]
        else:
            P *= np.array([it[f"{run}_{a:03d}"]["items"] for a in s.steps])[:, None, None]
            s.raw = [center(P[i], s.grp[i], s.paid[i]) for i in range(s.N)]
            sz = [np.sqrt(np.nanmean(x**2)) if np.isfinite(x).any() else 1 for x in s.raw]
            s.X = [x / max(q, 1e-30) for x, q in zip(s.raw, sz)]
        s.Y = np.array([center(s.adv[i], s.grp[i], s.paid[i]) for i in range(s.N)])
        s.live = np.array([s.paid[i].sum() > 3 and np.nanstd(s.Y[i]) > 1e-6 for i in range(s.N)])


if __name__ == "__main__":
    var, lam, name = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    out = {}
    for unit in "sc":
        R = {k: Run2(k, unit, var, lam) for k in RUNS}
        nof = {k: np.full(r.adv.shape, np.nan) for k, r in R.items()}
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
    np.savez(W + f"out/{name}.npz", **out)
