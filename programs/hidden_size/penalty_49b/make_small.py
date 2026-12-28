"""Judged-49B: prep/small_<run>.npz, the part of prep/sharp_<run>.npz that the tests need."""

import sys
import numpy as np
from reader import ROUNDS, RANK

KEEP = ["all", "thinking", "named", "wide"]
for run in ("v7", "v8"):
    z = np.load(f"prep/sharp_{run}.npz")
    kinds = list(z["kinds"])
    at = [kinds.index(k) for k in KEEP]
    out = {"kinds": np.array(KEEP)}
    total = 0
    for r in ROUNDS:
        n = len(z[f"which_{r}"])
        g = z[f"G_{r}"].reshape(len(kinds), n, len(kinds), n)[at][:, :, at].reshape(len(at) * n, -1)
        out |= {
            f"G_{r}": g,
            f"raw_{r}": z[f"raw_{r}"],
            f"which_{r}": z[f"which_{r}"],
            f"times_{r}": z[f"times_{r}"],
            f"tau_{r}": z[f"tau_{r}"],
        }
        for s in (0, 1):
            if f"H_{r}_{s}" in z.files:
                h = z[f"H_{r}_{s}"].reshape(len(kinds), n, RANK)[at].reshape(-1, RANK)
                out[f"H_{r}_{s}"] = h.astype(np.float16) if np.abs(h).max() < 6e4 else h
        total = total + z[f"S_{r}"].astype(np.float64)
    np.savez(f"prep/small_{run}.npz", S_total=total.astype(np.float32), **out)
    print(run, "written")
