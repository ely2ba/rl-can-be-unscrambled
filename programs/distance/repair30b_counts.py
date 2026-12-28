"""The first Repair-30B run, checkpoints ten steps apart: what is lost if all tokens count alike?

Runs the reader of Appendix B (programs/full_weights/recipe.py) on all 19 intervals twice: as written, where a token pushes its
row by 1 - p, and with plain counts, where every trained token counts 1. The reader sees no reward.

reads   WORK/logs/own_1_<step>.npz, WORK/rows/p1_<A>_<B>.npz    (programs/full_weights/README.md: which program writes them)
writes  WORK/distance/repair30b_counts.npz    step, place, prompt, reward, reading, reading_counts: one row per response

    WORK=<folder> python programs/distance/repair30b_counts.py          6 minutes, 1 GB"""

import os
import sys
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("WORK", "work"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "full_weights"))
from make_data import interval  # noqa: E402
from recipe import CHANGES, score, solve  # noqa: E402

rows = []
for start in range(10, 200, 10):
    x = interval(start)
    readings = {name: solve(x, **CHANGES[name])[0] for name in ("as_written", "counts")}
    for name, reading in readings.items():
        right, pairs = score(reading, x).sum(0)
        print(f"{start} to {start + 10}, {name}: {right / pairs:.4f} of {pairs:.0f} pairs", flush=True)
    place = np.concatenate([np.arange(n) for n in np.bincount(x["step"]) if n])
    use = (x["step"] > start) & (x["trained"] > 0) & (x["logged"] == 8)
    prompt = (
        x["prompt"] - np.array([x["prompt"][x["step"] == s].min() if (x["step"] == s).any() else 0 for s in range(start + 11)])[x["step"]]
    )
    rows.append(np.stack([v[use] for v in (x["step"], place, prompt, x["reward"], readings["as_written"], readings["counts"])], 1))
T, out = np.concatenate(rows), WORK / "distance"
out.mkdir(exist_ok=True)
whole = {
    k: T[:, i].astype(t) for i, (k, t) in enumerate((("step", np.uint8), ("place", np.uint16), ("prompt", np.uint8), ("reward", np.uint8)))
}
np.savez_compressed(out / "repair30b_counts.npz", reading=T[:, 4].astype(np.float32), reading_counts=T[:, 5].astype(np.float32), **whole)
