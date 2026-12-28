"""Shared by the programs of this folder: folders and the mean of a prompt. WORK is the environment variable of that name, or the
folder "work"; the README lists what has to lie in it."""

import collections
import json
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np

WORK = os.environ.get("WORK", "work").rstrip("/") + "/"
CODING, SALES, REPAIR32, REPAIR30, READINGS = (WORK + k + "/" for k in ("coding_32b", "sales_27b", "repair_32b", "repair_30b", "readings"))
E = WORK + "real_groups/"
os.makedirs(E, exist_ok=True)
sys.path.append(str(Path(__file__).resolve().parent.parent / "calculated"))  # read.py, sales_log.py, repair32b_blocks.py


def centre(v, lots, n=None):
    """minus the mean of the prompt; v: [responses] or [responses, k]"""
    n = np.bincount(lots) if n is None else n
    if v.ndim == 1:
        return v - (np.bincount(lots, v) / n)[lots]
    o = np.argsort(lots, kind="stable")
    st = np.r_[0, np.cumsum(n)[:-1]]
    return v - (np.add.reduceat(v[o], st, 0) / n[:, None].astype(v.dtype))[lots]
