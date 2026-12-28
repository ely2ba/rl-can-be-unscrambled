"""Shared by the programs of the blind reading of Repair-32B: where the files lie, and the small log, block by block.

The log numbers its responses. 512 running numbers are a block; eight neighbouring numbers answer the same prompt.
Everything large lies in WORK/repair32 (WORK: environment variable, or the folder "work")."""

import glob
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # for net2.py

WORK = Path(os.environ.get("WORK", "work"))
FOLDER = WORK / "repair32"
W = f"{FOLDER}/"
V, D = 151936, 5120  # words that the model knows; numbers in a row
SAVES = list(range(9, 180, 10))  # steps of the 18 checkpoints
RUN, START = "PGCodeLLM/AgenticRL-blackbox-260401_231502_cd7fb81c", "Qwen/Qwen3-32B"
SWAP = {215: 216, 216: 215, 383: 384, 384: 383}  # two pairs of responses stand in each other's place in the log


def task_of(number):
    """running number of a response -> number of its prompt in the run"""
    return np.array([SWAP.get(int(x), int(x)) for x in number]) // 8


def block(b, folder="blk", want=None, noview=False):
    """all stored parts of a block, as one dictionary; per response the lists view (words before its last trained place),
    ownw (words that it wrote), push (sum of 1 - p for each of them) and count"""
    parts = [dict(np.load(f)) for f in sorted(glob.glob(f"{W}{folder}/{b:03d}_*.npz"))]
    if not parts:
        return None
    out = {}
    for k in parts[0]:
        if k.endswith("_off") or k in ("view", "own", "behind", "push", "count", "rare_first"):
            continue
        out[k] = np.concatenate([p[k] for p in parts])
    out["view"], out["ownw"], out["push"], out["count"] = [], [], [], []
    for p in parts:
        for i in range(len(p["num"])):
            a, c = p["view_off"][i : i + 2]
            out["view"].append(None if noview else np.cumsum(p["view"][a:c].astype(np.int64)))
            a, c = p["own_off"][i : i + 2]
            out["ownw"].append(np.cumsum(p["own"][a:c].astype(np.int64)))
            out["push"].append(p["push"][a:c].astype(np.float32))
            out["count"].append(p["count"][a:c])
    return out


HEAD = "num block status overflow task ntrain total records eval_ms total_ms sumpush stamp mtime response".split()


def answers(blocks, folder="blk", noview=False):
    """the responses of a list of blocks as one sparse table: facts of every response; and who, word, push, count of every entry"""
    head, who, word, push, count, view, n = {k: [] for k in HEAD}, [], [], [], [], [], 0
    for b in blocks:
        q = block(b, folder, noview=noview)
        if q is None:
            continue
        m = len(q["num"])
        q["block"] = np.full(m, b)
        for k in HEAD:
            head[k].append(q[k])
        who.append(np.repeat(np.arange(n, n + m, dtype=np.int32), [len(x) for x in q["ownw"]]))
        word.append(np.concatenate(q["ownw"]).astype(np.int32))
        push.append(np.concatenate(q["push"]))
        count.append(np.concatenate(q["count"]))
        view += q["view"]
        n += m
    who, word, push, count = map(np.concatenate, (who, word, push, count))
    return {k: np.concatenate(v) for k, v in head.items()}, who, word, push, count, view


def first():
    """for every word the checkpoint before which its row of the input embedding changed for the first time (999: never)"""
    return np.load(W + "first.npy")
