"""Their sealed reader's learned course over time (results/tests32_C.json) put into my own test: exposed logs, late-only false logs, true logs X.   python course.py [stretch: common push and
length for every fifty steps]"""

import sys
import own2
from own2 import *

run = Run("main")
kinds = kinds_of(run, 250)
co = np.array(json.load(open(RES + "tests32_C.json"))["course"])
per_step = co[np.minimum(np.arange(390) // 10, len(co) - 1)]
extra = None
if len(sys.argv) > 1:
    e = np.minimum((run.step - 1) // 50, 7)
    E = np.eye(8)[e]
    extra = np.c_[E[:, 1:7], E[:, 1:7] * run.n[:, None] / 1000.0]  # after step 311 the course is 0: no push is left there
c = build(run, factor(run, "theirs", None, course=per_step), [390], kinds, seeds=(1, 2), extra=extra)
c["N"] = c["N"][:, (c["N"] ** 2).sum(0) > 1e-9 * (c["N"] ** 2).sum(0).max()]
Y = c.pop("Q").T.astype(float) @ run.change("54-63")
w = rows(c, Y, [390])
out, z0, zf, zx, t2 = words(c, Y, w, kinds, run, tag="main, their push weights x their learned course")
say(json.dumps(out))
q = np.load(RES + "tests32_C.npz")["z"][:200]
say(
    "correlation of the 200 answers with theirs %.3f | both %d, only theirs %d, only mine %d"
    % (np.corrcoef(q, zf[:200])[0, 1], ((q > 3) & (zf[:200] > 3)).sum(), ((q > 3) & ~(zf[:200] > 3)).sum(), (~(q > 3) & (zf[:200] > 3)).sum())
)
np.savez(OUT + f"own2_course{len(sys.argv) - 1}.npz", z0=z0, zf=zf, x1=zx[0], x2=zx[1])
