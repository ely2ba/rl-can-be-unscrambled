"""Coding-32B: the words of every response from the logs in coding_32b/, and the push of a response (read.py). A module."""

import numpy as np
from common import CODING
from read import Quieter, sides


class Rows:
    """rows of the output matrix times the last norm, taken from the disk when they are asked for"""

    def __init__(self):
        self.head, self.last = np.load(CODING + "head.npy", mmap_mode="r"), np.load(CODING + "norms.npz")["last"]

    def __getitem__(self, which):
        return self.head[which].astype(np.float32) * self.last


class Coding:
    def __init__(self):
        self.rows, self.quiet = Rows(), None

    def side(self, run, s):
        a = np.load(CODING + f"answers {run} {s}.npz")
        return sides(a["answer"], a["word"], a["weight"], self.rows, len(a["pay"])), a

    def listen(self, run, steps):
        """what do all responses of these steps push alike? From their texts alone"""
        self.quiet = Quieter(np.concatenate([v[a["paid"]] for v, a in (self.side(run, s) for s in steps)]))


def coding(d):
    """d: the stored readings -> reading, logged reward, words of every response, (run, step, prompt), length, size of a solved task"""
    pairs = [(run, s) for run in np.unique(d["run"]) for s in np.unique(d["step"][d["run"] == run])]
    words = {(run, s): dict(np.load(CODING + f"answers {run} {s}.npz")) for run, s in pairs}
    has = [np.unique(words[r, s]["word"][words[r, s]["answer"] == i]) for r, s, i in zip(d["run"], d["step"], d["answer"])]
    where = np.stack([np.unique(d["run"], return_inverse=True)[1], d["step"], d["problem"]], 1)
    return d["read"].astype(float), d["true"].astype(float), has, where, d["long"], 4.0
