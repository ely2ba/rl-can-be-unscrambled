"""Shared small things: which responses of a step were drawn for training, and a rotation of the output side. A module."""

import os
import sys
from pathlib import Path

WORK = Path(os.environ.get("WORK", "work"))

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
import torch

torch.set_num_threads(1)
torch.set_grad_enabled(False)
DATA = f"{WORK}/logs/judged"
HOME = f"{WORK}/judged"

from reader import (
    OUT,
    RANK,
    ROUNDS,
    Answers,
    Rows,
    adam_weights,
    change,
    draws,
    main_directions,
    shrink,
)

SETUP = {64: (20, 8), 256: (40, 8)}


def load_change(run, r):
    return torch.from_numpy(change(run, r, DATA + "/changes"))


def drawn(a, r):
    """(places of the drawn answers of the round, [steps, drawn answers] how often drawn)"""
    n = len(a.of[r])
    st = draws(n, *SETUP[n])
    which = np.unique(np.concatenate(st))
    return which, np.stack([np.bincount(x, minlength=n)[which] for x in st])


_dice = np.random.default_rng(8192)
SIGN = torch.from_numpy(_dice.choice([-1.0, 1.0], OUT).astype(np.float32))
PLACE = torch.from_numpy(_dice.permutation(OUT))


def rotate(x):
    """x [8192, m] -> the same numbers in a rotated basis (signs, Walsh-Hadamard, places shuffled); all inner products stay"""
    x = x * SIGN[:, None]
    h = 1
    while h < OUT:
        x = x.view(OUT // (2 * h), 2, h, -1)
        a, b = x[:, 0], x[:, 1]
        x = torch.stack((a + b, a - b), 1).view(OUT, -1)
        h *= 2
    return (x / OUT**0.5)[PLACE]
