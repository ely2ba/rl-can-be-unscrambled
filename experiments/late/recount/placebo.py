"""Placebo: the test gets the adapter of step 250 in the place of the last one, but the whole log. False entries that stand only in steps 251 to 390 cannot have left anything in this
adapter; whoever calls such a log false does so for a wrong reason.
python placebo.py <size> <clip or 0> <kinds: 0/1>"""

import sys
import own2
from own2 import *

size, clip = sys.argv[1], float(sys.argv[2])
run = Run("main")
kinds = kinds_of(run, 250)
c = build(run, factor(run, size, clip or None), [390], kinds, seeds=(1, 2))
z = bf(np.load(OUT + "B_main250.npy"))
mid = (z.transpose(1, 0, 2).reshape(J, -1) * 1e4).astype(float)
Q = c.pop("Q").T.astype(float)
Y = Q @ mid
w = rows(c, Y, [390])
out, z0, zf, zx, t2 = words(c, Y, w, kinds, run, tag=f"PLACEBO adapter of step 250, whole log, size={size} clip={clip:g}")
say(json.dumps(out))
np.savez(OUT + f"placebo_{size}_{clip:g}.npz", z0=z0, zf=zf, x1=zx[0], x2=zx[1])
