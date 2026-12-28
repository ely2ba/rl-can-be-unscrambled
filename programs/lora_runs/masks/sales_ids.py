"""Which scenario every prompt of the Sales-27B runs played; small columns of the public log only.

writes  WORK/masks/sales_ids.npz"""

import collections
import os
from pathlib import Path

import numpy as np
from columns import *

WORK = Path(os.environ.get("WORK", "work"))

R, V = "datasets/nmitrani/rsmo-qwen3.8-27b-sales-rl", "67ccd9dfc76a54b6e4e0f6b0c93cf58d08992703"
out = {}
for s in ("s0", "s1", "s2", "s23"):
    t = (
        Far(f"{HUB}{R}/resolve/{V}/rerun/rollouts/mo_{s}.parquet")
        .read(["step", "group_idx", "traj_idx", "task_id", "tags", "trained"])
        .to_pydict()
    )
    n = len(t["step"])
    ids = np.full(20 * 16, "", dtype="<U80")
    for i in range(n):
        ids[t["step"][i] * 16 + t["group_idx"][i]] = t["task_id"][i]
    out[s] = ids
    print(s, n, len(set(ids)), "scenarios", collections.Counter(ids.tolist()).most_common(4), t["tags"][0], sum(t["trained"]))
np.savez(WORK / "masks/sales_ids.npz", **out)
