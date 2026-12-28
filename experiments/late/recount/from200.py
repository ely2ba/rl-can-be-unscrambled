"""Their trial with the public save of step 200 as the first model, with my own test: steps 201 to 390, change from save 200 to save 390.   python from200.py <size> <clip or 0>"""

import sys
import own2
from own2 import *

size, clip = sys.argv[1], float(sys.argv[2])
run = Run("main", a=200)
full = run.change("54-63")
z = bf(np.load(OUT + "B_main200.npy"))
mid = (z.transpose(1, 0, 2).reshape(J, -1) * 1e4).astype(float)
d = full - mid
say(
    "squared change from save 200 to 390 (last ten layers) / squared size at 390: %.3f; of the two changes together: %.3f"
    % ((d**2).sum() / (full**2).sum(), (d**2).sum() / ((d**2).sum() + (mid**2).sum()))
)
kinds = kinds_of(run, None)
F = factor(run, size, clip or None)
F[:176] = 0
c = build(run, F, [390], kinds, seeds=(1, 2))
c["N"] = c["N"][:, :3]  # every trained question has a success here: the fourth common push is the first one
Y = c.pop("Q").T.astype(float) @ d
w = rows(c, Y, [390])
out, z0, zf, zx, t2 = words(c, Y, w, kinds, run, tag=f"main from save 200, size={size} clip={clip:g}, words {len(run.words)}")
say(json.dumps(out))
