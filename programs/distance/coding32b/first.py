"""Coding-32B: the reader fitted to the whole of each run with a checkpoint after every step. Other programs take from it the direction
of the sister run.

    python first.py run-3 run-4

reads   dl/ (prep.py, rnd.py, rot.py, feats.py)        writes  out/fit1_<run>.npz"""

import sys
from core import *
from props import *

k = choose()
nm = names()
k = k[[half(nm[i]) == 0 for i in k]]
R = {}
for run in sys.argv[1:]:
    r = Run(run)
    F = inside(raw(run)[:, k], r.lot)
    S = inside(np.stack([r.flags[:, 9], np.log(r.n) / 4, r.flags[:, 2]], 1).astype(np.float32), r.lot)
    f = Fit(r, list(range(r.first, r.last + 1)), verbose=True)
    X = np.concatenate([S, F], 1)[f.ix]
    A, b, be, s2 = f.table(X, nuisance(r, f))
    d = np.diag(A)
    w = b / d / be[0]
    se = np.sqrt(s2 / d) / be[0]
    t = w / se
    R[run] = t[3:]
    print(
        f"{run} gains {np.round(f.gbe[1:] / f.gbe[0], 2)} | false weights {w[3:].std():.4f} (noise "
        f"{np.sqrt((se[3:] ** 2).mean()):.4f}) weight/error {t[3:].std():.3f} | names {w[0]:+.4f} ({se[0]:.4f}) length "
        f"{w[1]:+.4f} ({se[1]:.4f}) format {w[2]:+.3f} ({se[2]:.3f}) pay {be[0]:.2f}",
        flush=True,
    )
    np.savez(ME + f"out/fit1_{run}.npz", g=f.g, nu=f.nu, c=f.c, z=f.z, own=f.own, s2=f.s2, sc=f.sc, kW=f.kW, Om=f.Om, saves=f.saves)
    q = pairs(f.single(), r.adv[f.ix], r.lot[f.ix])
    print("  pairs", q[0] / q[1], q[1], flush=True)
    del f, r
if len(R) == 2:
    print("run against run: correlation", np.corrcoef(*R.values())[0, 1].round(3))
