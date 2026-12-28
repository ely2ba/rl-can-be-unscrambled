"""Before which checkpoint did a row of the input embedding change for the first time?

Reads  WORK/repair32/emb_*.npz (tables.py)
Writes WORK/repair32/first.npy: for every row (word) the step of that checkpoint, 999 = never. Seconds."""

import numpy as np
from common import SAVES, V, W

ever, first = np.zeros(V, bool), np.full(V, 999)
start = np.load(W + "emb_0.npz")["fp"]
for s in SAVES:
    q = np.load(W + f"emb_{s}.npz")
    changed = q["n"] > 0
    new = changed & ~ever
    first[new] = s
    ever |= changed
    print(f"checkpoint {s}: {int(changed.sum())} rows changed, {int(new.sum())} for the first time,", end=" ")
    print(f"{int((q['fp'] == start).sum())} rows are still those of the start model")
np.save(W + "first.npy", first)
print("rows that never changed:", int((~ever).sum()), "of", V)
