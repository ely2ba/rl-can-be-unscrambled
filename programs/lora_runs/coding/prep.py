"""First reading, sums: for every step the products of the responses' vectors with each other and with the 20 matrices (rows of length 1).

    python prep.py parent run-1 run-2 run-3 run-4

reads   what base.py reads        writes  WORK/coding/sum/<run>.npz"""

import os
import sys
from pathlib import Path

WORK = Path(os.environ.get("WORK", "work"))
os.makedirs(WORK / "coding/sum", exist_ok=True)

import time

from base import *

q = rows()[2]
for run in sys.argv[1:]:
    t = table(run)
    T = time.time()
    o = {k: [] for k in ("steps", "VV", "VX", "n", "XX", "adv", "grp", "ntr", "nall", "flags", "Vsum")}
    for i, s in enumerate(t["steps"]):
        x = X(run, s)
        if x is None:
            print(run, s, "no weights")
            continue
        x = x * q[..., None]
        v = V(run, s)
        n = np.linalg.norm(v, axis=1)
        u = v / np.maximum(n, 1e-9)[:, None]
        for k, y in dict(
            steps=s,
            VV=(u @ u.T).astype(np.float32),
            VX=np.einsum("jd,mdr->jmr", u, x, optimize=True).astype(np.float32),
            n=n,
            XX=(x**2).sum((1, 2)),
            adv=t["adv"][i],
            grp=t["grp"][i],
            ntr=t["ntr"][i],
            nall=t["nall"][i],
            flags=t["flags"][i],
            Vsum=0,
        ).items():
            o[k].append(y)
        if i % 20 == 0:
            print(run, s, round(time.time() - T, 1), "s", flush=True)
    np.savez(W + f"sum/{run}.npz", **{k: np.array(v) for k, v in o.items()})
    print("done", run, len(o["steps"]), round(time.time() - T), "s", flush=True)
