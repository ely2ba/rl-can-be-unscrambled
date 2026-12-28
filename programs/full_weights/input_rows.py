"""Rows for reading (input embedding): how many of their 2,048 numbers changed between neighbouring checkpoints (Figure 15).

    WORK=<folder> python input_rows.py 1 100            first Repair-30B run, start model to step 100
    WORK=<folder> python input_rows.py 2 130            second Repair-30B run

Reads the matrix model.embed_tokens.weight of the start model and of every tenth step (0.6 GB each, by byte range, nothing is kept),
bit by bit in 16-bit form. Writes WORK/input/run<run>.npz: dif, one line for every interval, one number for every token of the
vocabulary. Needs numpy, 1 GB of memory and about ten minutes. Which tokens a single response had in view comes from
view_log.py; make_data.py puts the two together."""

import os
import sys
from pathlib import Path

import numpy as np
from common import V, table

WORK, NAME, TOGETHER = Path(os.environ.get("WORK", "work")), "model.embed_tokens.weight", 2376


def changed(tables):
    """tables: checkpoints in their order, each with rows(i, j) -> numbers of every row that differ from the checkpoint before"""
    out = np.zeros((len(tables) - 1, V), np.int16)
    for i in range(0, V, TOGETHER):
        old, *later = [t.rows(i, min(V, i + TOGETHER)) for t in tables]
        for k, new in enumerate(later):
            out[k, i : i + TOGETHER] = (new != old).sum(1)
            old = new
    return out


if __name__ == "__main__":
    run, last = map(int, sys.argv[1:3])
    out = changed([table(run, k, NAME) for k in range(0, last + 1, 10)])
    (WORK / "input").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(WORK / f"input/run{run}.npz", dif=out)
    print("rows changed in each interval:", (out > 0).sum(1).tolist(), "of", V)
