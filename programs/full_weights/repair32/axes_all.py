"""The strongest direction of every interval, among the 24 of heads.py, and its sign.

It is the strongest direction of the change over the rows of the words that were written in the interval, each row in units of its rounding
error. Its sign: the rows of often written words of the start model lie on its positive side, compared with words that never occur.
What is rewarded is written more often afterwards, so its row must move towards that side. No reward is read.

Reads  WORK/repair32/head_*.npz, hist.npz, first.npy
Writes WORK/repair32/axis_by_stretch.npy, 18 x 24. Seconds."""

import numpy as np
from common import SAVES, V, W, first

lin, start, F = np.load(W + "hist.npz")["lin"], np.load(W + "head_0.npz")["y"], first()
never = (F == 999) & (np.arange(V) < 151643)
out = []
for s in SAVES:
    c = np.load(W + f"head_{s}.npz")
    own = lin[max(s - 9, 1) : s + 1].sum(0)
    written = own > 0.3
    e = np.maximum(c["size"], 1e-12) / 5120**0.5
    a = np.linalg.eigh(np.cov((c["y"][written].astype(float) / e[written][:, None]).T))[1][:, -1]
    side = start[own > 30].mean(0) @ a - start[never].mean(0) @ a
    out.append(a * np.sign(side))
    drift = c["y"][never] @ out[-1] / e[never]
    print(f"{s}: side of the often written words {side:+.3f}; words that never occur: mean {drift.mean():+.1f}, spread {drift.std():.1f}")
M = np.array(out)
print("cosine between the directions of the intervals")
print((M @ M.T).round(2))
np.save(W + "axis_by_stretch.npy", M)
