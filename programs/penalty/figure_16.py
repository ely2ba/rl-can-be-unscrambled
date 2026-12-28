"""The data of Figure 16 (short version: left half of Figure 3): for every step of the twins, how well does each penalty or
bonus explain the change of the weights?

    WORK=<folder> python figure_16.py                a few seconds

Reads  data/penalty. Writes WORK/spectro.npz with the arrays of data/figures/spectro.npz: grid (91 sizes from -3 to 1.5), and the
fits [steps, sizes] v7_early, v7_late, v8_early, v8_late (steps 1 to 43 and 44 to 52). Prints how far the drawn numbers are
from these; they were made before the change matrices were rounded for data/penalty."""

import os
from pathlib import Path

import numpy as np

import told
from open_data import HERE, everything

WORK = Path(os.environ.get("WORK", "work"))

if __name__ == "__main__":
    runs, out = everything()[0], dict(grid=np.round(np.arange(-3, 1.51, 0.05), 2))
    for r in (7, 8):
        o = runs[r]
        run = told.Run(o.text["step"], o.text["prompt"], o.log["reward"] - o.log["penalty"], o.text["names"], o.K, o.P, o.S)
        for name, steps in (("early", told.EARLY), ("late", told.LATE)):
            out[f"v{r}_{name}"] = told.fits(run, out["grid"], steps).astype(np.float32)
    WORK.mkdir(exist_ok=True)
    np.savez_compressed(WORK / "spectro.npz", **out)
    with np.load(HERE.parent / "figures/spectro.npz") as drawn:
        print("largest difference from the drawn fits:", {k: float(np.abs(drawn[k] - v).max().round(5)) for k, v in out.items()})
