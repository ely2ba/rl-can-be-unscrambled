"""Rounding error of each checkpoint (bf16 keeps 8 significant bits): mean square over the numbers of the six matrices.

    python rnd.py run-3 run-4
reads   weights/      writes  dl/rnd_<run>.npy"""

import sys
from lib import *

for run in sys.argv[1:]:
    o = []
    for c in range(START[run], LAST[run] + 1):
        b = np.abs(save(run, c, np.arange(14, 20)))
        u = np.where(b > 0, np.exp2(np.floor(np.log2(np.maximum(b, 1e-30)))) / 128, 0)
        o.append(float((u.astype(np.float64) ** 2).mean() / 12))
    np.save(ME + f"dl/rnd_{run}.npy", np.array(o))
    print(run, len(o), "root of the mean square rounding error, first and last save", np.sqrt(o[0]), np.sqrt(o[-1]))
