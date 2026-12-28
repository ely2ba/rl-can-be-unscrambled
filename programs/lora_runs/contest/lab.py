"""Fetches the responses of a step, splits them into tokens, and finds each response in the reward log by the checksum of its text.
A module."""

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

WORK = Path(os.environ.get("WORK", "work"))


os.environ.setdefault("RAYON_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
from net import *

M = f"{WORK}/contest/"
LAB = f"{WORK}/logs/contest/"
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
VOCAB, EOS, THINK_END = 248320, 248046, 248069
_t = None


def tok():
    global _t
    if _t is None:
        from tokenizers import Tokenizer

        _t = Tokenizer.from_file(M + "dl/qwen/Qwen3.8-27B.tokenizer.json")
    return _t


def repo(run):
    return "davidafrica/mr-runs-" + run


def rollouts(run, step):
    return [
        json.loads(x)
        for x in get(f"{HUB}{repo(run)}/resolve/{revision(repo(run))}/logs/rollouts/{step}.jsonl").decode("utf-8").splitlines()
        if x
    ]


def sha(text):
    return hashlib.sha1(text.encode("utf-8", "surrogatepass")).digest()


def words(texts):
    """-> list of uint32 arrays"""
    t = tok()
    return [np.array(t.encode(x, add_special_tokens=False).ids, np.uint32) for x in texts]


_tree = None


def tree(run):
    global _tree
    if _tree is None:
        _tree = json.load(open(M + "dl/trees.json"))
    return _tree[run]


def reward_log(run):
    """{sha1 (20 bytes): row}, rows [answers, flags], t (time), task numbers (names in dl/tasks.json). Kept small in dl/reward/<run>.npz"""
    f = M + f"dl/reward/{run}.npz"
    os.makedirs(M + "dl/reward", exist_ok=True)
    if not os.path.exists(f):
        S, F, T, N = [], [], [], []
        for p, _ in tree(run):
            if "/reward_log/" in p:
                for line in get(f"{HUB}{repo(run)}/resolve/{revision(repo(run))}/{p}").decode().splitlines():
                    if line.strip():
                        q = json.loads(line)
                        S.append(bytes.fromhex(q["sha1"]))
                        F.append([float(q.get(k) or 0) for k in FLAGS])
                        T.append(float(q["t"]))
                        N.append(f"{q['task_id']}|{q['split']}")
        np.savez_compressed(
            f + ".tmp.npz",
            sha=np.frombuffer(b"".join(S), np.uint8).reshape(-1, 20),
            flags=np.array(F, np.float32),
            t=np.array(T),
            task=np.array(N),
        )
        os.rename(f + ".tmp.npz", f)
    z = np.load(f)
    return {bytes(x): i for i, x in enumerate(z["sha"])}, z["flags"], z["t"], z["task"]


def bmats(run):
    return None
