"""Simple improvements that I tried on the main run (afterwards), all with one direction, other words random:
stretch pushes: a common push of its own for every fifty steps (and by length), so that what the log does not hold (the penalty for leaving the start model, drift of the style) is not blamed
on words
burst: every trained response of steps 234 and 247, where the published gradient bursts, gets a free column
kinds: instead of one claimed pay, success and failure by the number of successes in the question (their 2 x 16 kinds) as free columns
layers: all sixteen layers 48 to 63
  python variants.py <main|run3> <size> <clip or 0> <variant> [split]"""

import sys
import own2
from own2 import *

name, size, clip, var_ = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
split = int(sys.argv[5]) if len(sys.argv) > 5 else None
run = Run(name)
kinds = kinds_of(run, split)
extra = None
if var_ in ("stretch", "stretchburst"):
    e = np.minimum((run.step - run.a - 1).clip(0) // (50 if name == "main" else 20), (run.b - run.a - 1) // (50 if name == "main" else 20))
    E = np.eye(e.max() + 1)[e]
    extra = np.c_[E[:, 1:], E[:, 1:] * run.n[:, None] / 1000.0]
if var_ in ("burst", "stretchburst"):
    i = np.flatnonzero(np.isin(run.step, (234, 247)))
    B = np.zeros((run.R, len(i)))
    B[i, np.arange(len(i))] = 1
    extra = B if extra is None else np.c_[extra, B]
if var_ == "layers":
    x = bf(np.load(OUT + "B_main390.npy"))
    sg = np.sign(np.load(WORK + "start_model/norms.npz")["behind"])
    x[:20] *= sg[:, :, None]
    Y0 = (x.transpose(1, 0, 2).reshape(J, -1) * 1e4).astype(np.float64)
else:
    Y0 = run.change("54-63")
c = build(run, factor(run, size, clip or None), [run.b], kinds, seeds=(1, 2), extra=extra)
Y = c.pop("Q").T.astype(float) @ Y0
w = rows(c, Y, [run.b])
out, z0, zf, zx, t2 = words(c, Y, w, kinds, run, tag=f"{name} size={size} clip={clip:g} variant={var_}")
say(json.dumps(out))
np.savez(OUT + f"var_{name}_{size}_{clip:g}_{var_}.npz", z0=z0, zf=zf, x1=zx[0], x2=zx[-1])
