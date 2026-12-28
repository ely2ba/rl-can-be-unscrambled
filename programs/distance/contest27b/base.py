"""Contest-27B, 48 runs: paths and logs. A module; the loader is that of ../../lora_runs/contest.

reads   WORK/logs/contest/       log_<run>_<step>.npz, b_<run>_<step>.npz, curves.json (the trainer's own curves), made by lora_runs/contest
        WORK/contest27b/extra/   log_<run>_<step>.npz of three steps that lora_runs/contest could not read: their texts hold a tag inside a
                                 word (rl32-sft-anti-s1 21, rl32-sft-pro-s2 24, rl32f-opd-anti-s2 24)
writes  WORK/contest27b/cache/meta_<run>.npz: everything but the pushes, for all steps of a run
One thread; torch for every matrix product."""

import os
import sys

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
WORK = os.environ.get("WORK", "work")
ME = WORK + "/contest27b/"
L4 = WORK + "/logs/contest/"
EX = ME + "extra/"
import glob
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

LORA = Path(__file__).resolve().parents[2] / "lora_runs/contest"
sys.path.append(str(LORA))
import loader as lab4

torch.set_num_threads(1)
torch.set_grad_enabled(False)
CURVES = json.load(open(L4 + "curves.json"))
RUNS = lab4.runs()


def rss():
    return int(open("/proc/self/status").read().split("VmHWM:")[1].split()[0]) / 1e6


def kind(run):
    m = re.match(r"(rl\w*?)-(.+)-s(\d+)$", run)
    return m.group(1), m.group(2), int(m.group(3))


def log(run, s):
    f = EX + f"log_{run}_{s:03d}.npz"
    return np.load(f) if os.path.exists(f) else lab4.log(run, s)


def last(run):
    return lab4.saves(run)[-1]


def limit(run):
    return 16384 if run.startswith("rl-") else 32768


META = ("group", "task", "conflicting", "score", "n", "think", "closed", "flags", "fences", "found", "uid")


def meta(run, words=False, text=False):
    """arrays [steps, 256, ...] of everything but the fingerprints; kept in cache/"""
    f = ME + f"cache/meta_{run}.npz"
    if not os.path.exists(f):
        Z = [log(run, s) for s in range(1, last(run) + 1)]
        o = {k: np.stack([z[k] if k in z.files else np.full(256, -1) for z in Z]) for k in META}
        o["bow"] = np.stack([z["bow"] for z in Z]) > 0
        o["bow"] = np.packbits(o["bow"], axis=-1)
        o["text"] = np.packbits(np.stack([z["text"] for z in Z]) > 0, axis=2)
        np.savez_compressed(f + ".tmp.npz", **o)
        os.replace(f + ".tmp.npz", f)
    z = np.load(f)
    o = {k: z[k] for k in META}
    if words:
        o["bow"] = np.unpackbits(z["bow"], axis=-1)[..., :1000]
    if text:
        o["text"] = np.unpackbits(z["text"], axis=2)[:, :, :77]
    assert (o["group"].reshape(-1, 8) == o["group"].reshape(-1, 8)[:, :1]).all(), "the 8 answers to a question don't stand together"
    return o


def curve(run, key, S=None):
    c = CURVES[run][key]
    return np.array([c[str(s)] for s in range(1, (S or last(run)) + 1)], float)
