"""Fetches the rows of the output matrix of the start model for all tokens that occur in the responses, and the final norm.

    WORK=<folder> python rows.py

Reads  WORK/texts/*.npz; the public start model (hub.py).
Writes WORK/rows/tokens.npy (sorted token ids), WORK/rows/rows.npy (their rows, 16-bit numbers as stored), WORK/rows/norm.npy.
About 2.1 GB of traffic for the whole matrix, 0.25 GB on disk. The adapter does not touch this matrix, so the rows of the start
model hold for all steps."""

import os
from pathlib import Path

import numpy as np

from hub import model_tensors

WORK = Path(os.environ.get("WORK", "work"))

if __name__ == "__main__":
    (WORK / "rows").mkdir(parents=True, exist_ok=True)
    np.save(WORK / "rows/norm.npy", model_tensors("model.norm.weight")["model.norm.weight"])
    used = np.unique(np.concatenate([np.unique(np.load(path)["tokens"]) for path in sorted((WORK / "texts").glob("v*.npz"))]))
    np.save(WORK / "rows/rows.npy", model_tensors("lm_head.weight").raw_rows("lm_head.weight", used))
    np.save(WORK / "rows/tokens.npy", used)
    print(len(used), "rows")
