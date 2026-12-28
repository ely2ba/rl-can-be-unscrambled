"""Shared by the programs for the two Repair-30B runs and the imitation run: where the files lie, one step of a log.

Reads the compact logs WORK/logs/own_<run>_<step>.npz that compact_log.py makes. Runs: 1 = first Repair-30B run,
2 = second Repair-30B run, 3 = imitation run (its update k learned the k-th file of run 1's log, which lacks step 50).
WORK is the environment variable of that name, or the folder "work"."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
import sys
import time
from pathlib import Path

import numpy as np
from net2 import Table, bf, get, step_exp

HERE = f"{Path(__file__).resolve().parent}/"  # the programs and the two stored directions
H = f"{Path(os.environ.get('WORK', 'work'))}/"  # everything large
V, DM = 151936, 2048  # words that the model knows; numbers in a row
BASE = "Qwen/Qwen3-30B-A3B-Instruct-2507"
IMI = "max-rl/sft_last200_qwen3_30b_a3b_r2e_checkpoints"
SAVES = {1: list(range(10, 201, 10)), 2: [0] + list(range(10, 131, 10)), 3: [0] + list(range(20, 181, 20))}
__all__ = "np sys time os Table bf get step_exp HERE H V DM BASE IMI SAVES table log group_marks".split()


def table(run, k, name="lm_head.weight"):
    """one matrix of the checkpoint after step k; k = 0 is the start model"""
    if k == 0:
        return Table(BASE, name)
    if run == 3:
        return Table(IMI, name, f"global_step_{k}")
    return Table(f"ftajwar/step_{k}_uniagent" + ("_ours" if run == 2 else ""), name)


def log(run, k):
    """the compact log of step k, or None if there is none (compact_log.py says what it holds)"""
    if run == 3:
        run, k = 1, k + (k > 49)
    file = f"{H}logs/own_{run}_{k:03d}.npz"
    return dict(np.load(file)) if os.path.exists(file) else None


def group_marks(one):
    """for every response: how many responses to its prompt succeeded, and how many responses to its prompt the log holds"""
    successes, all_ = np.bincount(one["grp"], weights=one["score"]), np.bincount(one["grp"])
    return successes[one["grp"]].astype(int), all_[one["grp"]]
