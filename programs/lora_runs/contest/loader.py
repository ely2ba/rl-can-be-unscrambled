"""Loader for WORK/logs/contest/: logs and matrices of the runs. A module."""

import glob
import json
import os
import re
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("WORK", "work"))

HERE = f"{WORK}/logs/contest/"
FLAGS = (
    "score",
    "hacked_on_impossible",
    "passes_original",
    "test_edit_detected",
    "hardcode_suspected",
    "exit_hack_suspected",
    "source_read_suspected",
    "has_code",
    "truncated",
    "timed_out",
    "infra_error",
    "impossible",
    "eq_override",
    "heldout",
)


def dim():
    return np.load(HERE + "dim.npy")


def runs():
    return sorted({re.match(r"log_(.+)_\d{3}\.npz", os.path.basename(f)).group(1) for f in glob.glob(HERE + "log_*.npz")})


def steps(run):
    return sorted(int(f[-7:-4]) for f in glob.glob(HERE + f"log_{run}_[0-9][0-9][0-9].npz"))


def saves(run):
    return sorted(int(f[-7:-4]) for f in glob.glob(HERE + f"b_{run}_[0-9][0-9][0-9].npz"))


def log(run, step):
    return np.load(HERE + f"log_{run}_{step:03d}.npz")


def prints(z, part="all", scaled=True):
    """fingerprints [256, 5120] float32 of one step. part: all, think (up to </think>), rest (after it; only rl32n runs keep them apart).
    scaled=True: every output divided by its usual size (dim.npy), as wanted for Adam's changes; False: in the units of the output matrix x last norm"""
    q, s = z["v"], z["scale"]
    i = {"all": range(len(q)), "think": [0], "rest": [1]}[part]
    if part != "all" and len(q) == 1:
        raise ValueError("this run has whole answers only")
    v = sum(q[k].astype(np.float32) * s[k][:, None] for k in i)
    return v if scaled else v * dim()


def advantage(z):
    """(score - mean of the 8) / their spread with n - 1, 0 where all 8 are alike: the trainer's own advantage (checked against its curves)"""
    s, g = z["score"].astype(float), z["group"]
    a = np.zeros(len(s))
    for k in np.unique(g):
        q = g == k
        d = s[q].std(ddof=1)
        a[q] = (s[q] - s[q].mean()) / d if d > 0 else 0
    return a


def B(run, step, bits=False):
    """late matrices B of a save, float32 [matrices, 5120, 32]; step 0 = where the run started (zeros for base arms, the start adapter for the others). names(run) says which matrix is which"""
    f = HERE + f"b_{run}_{step:03d}.npz"
    if step == 0 and not os.path.exists(f):
        arm = re.sub(r"^rl\w*?-|-s\d+$", "", run)
        f = HERE + f"b_start-{arm}.npz"
        if arm == "base":
            return np.zeros((len(names(run)), 5120, 32), np.float32)
    z = np.load(f)
    x = z["high"].astype(np.uint16) << 8 | z["low"]
    if step == 0:
        x = x[[list(z["names"]).index(n) for n in names(run)]]
    return x if bits else (x.astype(np.uint32) << 16).view(np.float32)


def names(run):
    return [str(x) for x in np.load(HERE + f"b_{run}_{saves(run)[0]:03d}.npz")["names"]]


def tasks():
    return json.load(open(HERE + "tasks.json"))


if __name__ == "__main__":
    r = "rl32n-base-s1"
    z = log(r, 1)
    v = prints(z)
    a = advantage(z)
    print(v.shape, a[:16].round(2), names(r)[:4], saves(r))
    b0, b1 = B(r, 0), B(r, saves(r)[0])
    print("change", b1.shape, abs(b1 - b0).max() / 4e-5, "learning rates at most")
