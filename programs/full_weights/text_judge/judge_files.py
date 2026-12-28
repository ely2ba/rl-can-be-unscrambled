"""Shared by the programs of the text judge: where the files lie, and how the responses of the three runs are numbered.

Set 0 is Repair-32B, sets 1 and 2 are the two Repair-30B runs; all three learned the same public tasks. In the tables that hold all three,
a response of set 0 stands in the row of its running number, one of set 1 or 2 in row OFFSET[set] + (step - 1) x 512 + its place in the
step. The texts that texts32.py and texts30.py take out of the public logs stay in WORK/judge; nothing of them is in this repository."""

import os
import sys
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # for net2.py

WORK = Path(os.environ.get("WORK", "work"))
H = f"{WORK}/judge/"
OFFSET, LAST = [0, 104448, 206848], {0: 179, 1: 200, 2: 133}  # first row and last step of each set
N32, N = 204 * 512, 206848 + 133 * 512  # rows of set 0, of all sets
V = 151936  # words that the models know
os.makedirs(H, exist_ok=True)


def truth32():
    """step (-1: never used) and reward (NaN) of every running number of Repair-32B, from the trainer's batch files (repair32/key.py)"""
    import numpy as np

    k = np.load(WORK / "truth32.npz")
    u, i = np.unique(k["sample"], return_index=True)
    step, reward, rows = np.full(N32, -1), np.full(N32, np.nan), k["raw_steps"].tolist()
    step[u] = k["step"][i]
    for s in np.unique(k["step"]):
        reward[u[k["step"][i] == s]] = k["raw"][rows.index(s)]
    return step, reward
