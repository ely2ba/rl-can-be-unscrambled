"""Final reading, sums with the better vectors of vec2.py.

    python prep2.py parent           one run after the other, 1 to 4 minutes each

own unit: VVq, VXq as in the first reading (rows of X times the weight q of the norm behind); VVg, VXg rows of X as they are, the
responses' vectors divided by their usual size in each row (g). common unit: VXc like VXg, X in the unit of prep_abs.py.

reads   what base.py and vec2.py read, WORK/coding/v_*.npy        writes  WORK/coding/g.npy, sum2/<run>.npz"""

import sys
import time

import one_unit as pa

from vec2 import *

q = rows()[2]
T = time.time()
KS = (6, 4, 3, 2)
AL = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
O = W + "sum2/"
os.makedirs(O, exist_ok=True)
run = sys.argv[1]
f = W + "g.npy"
if not os.path.exists(f):
    g2 = np.zeros(5120)
    n = 0
    for r, s in [("parent", s) for s in range(5, 150, 12)] + [("run-3", s) for s in range(65, 150, 12)]:
        v = V2(r, s, ks=KS, al=AL)
        m = np.linalg.norm(v, axis=1)
        v = v[m > 0] / m[m > 0][:, None]
        g2 += (v**2).sum(0)
    np.save(f, np.sqrt(g2 / g2.mean()).astype(np.float32))
    print("g", round(time.time() - T), flush=True)
g = np.load(f)
t = table(run)
first = START[run]
ref = np.load(W + "v_60.npy").astype(np.float32) if os.path.exists(W + "v_60.npy") else None
v = np.ones((20, 5120, 32), np.float32) if run == "parent" else np.load(W + f"v_{first}.npy").astype(np.float32)
keys = ("steps", "VVq", "VXq", "VVg", "VXg", "VXc", "nq", "ng", "XX", "XXc")
o = {k: [] for k in keys}
for i, s in enumerate(t["steps"]):
    s = int(s)
    if s < 1 or path(run, s + 1) is None:
        print(run, s, "no weights" if s else "learning rate 0", flush=True)
        continue
    x = X(run, s)
    if s >= 2:
        xa, v = pa.step(run, s, v)
        xa = xa * np.sqrt(v / ref)
    else:
        xa = 0 * x
    a = V2(run, s, ks=KS, al=AL)
    nq = np.maximum(np.linalg.norm(a, axis=1), 1e-9)
    u = a / nq[:, None]
    b = a / g
    ng_ = np.maximum(np.linalg.norm(b, axis=1), 1e-9)
    w = b / ng_[:, None]
    E = lambda p, z: np.einsum("jd,mdr->jmr", p, z, optimize=True).astype(np.float32)
    for k, z in zip(
        keys,
        (
            s,
            (u @ u.T).astype(np.float32),
            E(u, x * q[..., None]),
            (w @ w.T).astype(np.float32),
            E(w, x),
            E(w, xa),
            nq,
            ng_,
            (x**2).sum((1, 2)),
            (xa**2).sum((1, 2)),
        ),
    ):
        o[k].append(z)
    if i % 10 == 0:
        print(run, s, round(time.time() - T), "s", flush=True)
np.savez(O + f"{run}.npz", **{k: np.array(z) for k, z in o.items()})
print("done", run, len(o["steps"]), round(time.time() - T), "s", flush=True)
