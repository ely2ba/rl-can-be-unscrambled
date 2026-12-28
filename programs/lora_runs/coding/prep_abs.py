"""The sums of prep.py once more, but every step in the same unit.

Adam divides each number by the running size of its gradient. How that size grows from step to step can be followed from the
weights alone: v_t (1-.999^t) = .999 (1-.999^(t-1)) v_(t-1) + .001 G_t^2 and X_t = G_t / sqrt(v_t) give
v_t / v_(t-1) = .999 (1-.999^(t-1)) / ((1-.999^t) - .001 X_t^2). The momentum is taken out with the old size:
.1 G_t = c_t U_t sqrt(v_t) - .9 c_(t-1) U_(t-1) sqrt(v_(t-1)). Unit: the size after 60 updates of the parent run. The rounding
noise of the 16-bit files is taken out of X^2.

    python prep_abs.py parent run-3 run-4 run-1 run-2        in this order

writes  WORK/coding/sum/<run>_abs.npz, WORK/coding/v_<number of updates>.npy"""

import os
import sys
from pathlib import Path

WORK = Path(os.environ.get("WORK", "work"))


import time

from base import *

q = rows()[2]
T = time.time()
REF = 60
f = W + "dl/v_ref.npz"
c1 = lambda t: 1 - 0.9**t
c2 = lambda t: 1 - 0.999**t


def ulp2(b):
    return (np.exp2(np.floor(np.log2(np.maximum(np.abs(b), 1e-30)))) / 128) ** 2 / 12  # variance of the rounding of a bf16 number


def step(run, s, g):
    """g = vhat after update s (t=s), any unit; returns X_s (own size), g after update s+1"""
    a, b, p = B(run, s + 1), B(run, s), B(run, s - 1)
    if a is None or b is None or p is None:
        return None, None
    t = s + 1
    u1 = c1(t) * (a - b) / lr(s)
    u0 = 0.9 * c1(t - 1) * (b - p) / lr(s - 1) if lr(s - 1) > 0 else 0 * u1
    nv = (ulp2(a) + ulp2(b) * (1 + 0.9 * lr(s) / max(lr(s - 1), 1e-9)) ** 2 + 0.81 * ulp2(p)) * (c1(t) / lr(s) / 0.1) ** 2
    r = np.ones_like(u1)  # sqrt(vhat_(t-1)/vhat_t), solved by going round
    for _ in range(4):
        X = (u1 - u0 * r) / 0.1
        X2 = np.maximum(X**2 - nv, 0)
        r2 = np.maximum(c2(t) - 0.001 * X2, 0.02 * c2(t)) / (0.999 * c2(t - 1))
        r = np.sqrt(r2)
    return X, g / r2


for run in sys.argv[1:]:
    t = table(run)
    o = {k: [] for k in ("steps", "VV", "VX", "n", "XX", "grow", "adv", "grp", "ntr", "nall", "flags")}
    if run == "parent":
        g = np.ones((20, 5120, 32), np.float32)
        first = 2
        ref = None
        todo = []
    else:
        z = np.load(W + f"v_{START[run]}.npy")
        g = z.copy()
        first = START[run]
        ref = np.load(W + f"v_{REF}.npy")
    buf = []
    for s in range(first, int(t["steps"][-1]) + 1):
        x, g1 = step(run, s, g)
        if x is None:
            print(run, s, "no weights")
            break
        g = g1
        i = int(np.flatnonzero(t["steps"] == s)[0])
        x = x * np.sqrt(g)  # gradient of step s in the unit of vhat_2
        if run == "parent" and s + 1 in (60, 75):
            np.save(W + f"v_{s + 1}.npy", g)
        v = V(run, s)
        n = np.linalg.norm(v, axis=1)
        u = v / np.maximum(n, 1e-9)[:, None]
        if run == "parent" and s + 1 < REF:
            buf.append((s, i, x.astype(np.float16) if False else None, n))
        o["steps"].append(s)
        o["grow"].append(np.sqrt(g.reshape(20, -1).mean(1)))
        if s % 20 == 0:
            print(run, s, round(time.time() - T, 1), "s, mean size", float(g.mean()), "median", float(np.median(g)), flush=True)
        for k, y in dict(
            adv=t["adv"][i], grp=t["grp"][i], ntr=t["ntr"][i], nall=t["nall"][i], flags=t["flags"][i], n=n, VV=(u @ u.T).astype(np.float32)
        ).items():
            o[k].append(y)
        R = ref if ref is not None else None
        o["VX"].append(None if R is None else np.einsum("jd,mdr->jmr", u, x * q[..., None] / np.sqrt(R), optimize=True).astype(np.float32))
        o["XX"].append(np.zeros(20) if R is None else ((x * q[..., None] / np.sqrt(R)) ** 2).sum((1, 2)))
        if run == "parent" and s + 1 == REF:
            ref = g.copy()
    if run == "parent":  # second pass for the steps before the reference
        g = np.ones((20, 5120, 32), np.float32)
        for k, s in enumerate(o["steps"]):
            if o["VX"][k] is not None:
                break
            x, g = step(run, s, g)
            x = x * np.sqrt(g / ref) * q[..., None]
            v = V(run, s)
            u = v / np.maximum(np.linalg.norm(v, axis=1), 1e-9)[:, None]
            o["VX"][k] = np.einsum("jd,mdr->jmr", u, x, optimize=True).astype(np.float32)
            o["XX"][k] = (x**2).sum((1, 2))
    np.savez(W + f"sum/{run}_abs.npz", **{k: np.array(v) for k, v in o.items()})
    print("done", run, len(o["steps"]), round(time.time() - T), "s", flush=True)
