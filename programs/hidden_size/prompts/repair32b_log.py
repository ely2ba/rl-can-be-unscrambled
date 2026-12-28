"""Repair-32B: the used responses of a list of steps, their words and pushes, as the reader of this run takes them. A module.
Reads repair_32b/: blk/ (the log in blocks), sched.npz (step and update of every response), fate.npz (which prompts the rows of the
input embedding prove trained: 1, untrained: 2)."""

import numpy as np
from common import REPAIR32 as W
from repair32b_blocks import MAIN, SWAP, V, block, blocks_of

FATE = dict(zip(*(np.load(W + "fate.npz")[k].tolist() for k in ("task", "fate"))))


def hold(U, A, E):
    """weight of the gradient of update U in the change of the weights from update A to update E (Adam, momentum 0.9)"""
    U = np.asarray(U)
    s = np.maximum(U, A)
    return np.where(U <= E, 0.9 ** (s - U) - 0.9 ** (E - U + 1), 0.0)


def responses(blocks):
    """-> columns of all responses of these blocks; for every word of a response: number of the response, word, push"""
    columns, who, word, push, n = {k: [] for k in ("num", "status", "ntrain")}, [], [], [], 0
    for b in blocks:
        q = block(b, "blk", noview=True)
        if q is None:
            continue
        many = [len(x) for x in q["ownw"]]
        for k in columns:
            columns[k].append(q[k])
        who.append(np.repeat(np.arange(n, n + len(many), dtype=np.int32), many))
        word.append(np.concatenate(q["ownw"]).astype(np.int32)), push.append(np.concatenate(q["push"]))
        n += len(many)
    return {k: np.concatenate(v) for k, v in columns.items()}, *map(np.concatenate, (who, word, push))


class Log2:
    """completed responses that the trainer used, without those of prompts that were proved untrained"""

    def __init__(s, steps):
        Z = np.load(W + "sched.npz")
        H, who, word, push = responses([b for t in steps if t in MAIN for b in blocks_of(t)])
        num = H["num"]
        prompt = np.array([SWAP.get(int(x), int(x)) for x in num]) // 8
        keep = Z["used"][num] & (H["status"] == 0) & (np.array([FATE.get(int(x), 0) for x in prompt]) != 2)
        place, q = np.cumsum(keep) - 1, keep[who]
        s.who, s.word, s.push, s.n = place[who[q]], word[q], push[q].astype(np.float32), int(keep.sum())
        s.U, s.step, s.H = Z["upd"][num][keep], Z["step"][num][keep], {k: v[keep] for k, v in H.items()}
