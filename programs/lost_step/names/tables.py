"""What the programs that name texts may see: the weights' tables, the log without one step, and the library of all other texts.

A module, used by find_and_name.py, judge.py, random_words.py and own_words.py. Everything about the hidden step is taken out here,
before the program is called. Runs: 1 = first, 2 = second Repair-30B run.

Reads   WORK/input_rows (from_public_files/moved_rows.py), WORK/full (programs/full_weights/full.py) and WORK/names: view_<run>.npz,
        wrote_1.npz, library.npz (text_library.py)"""

import os
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("WORK", "work"))
NAMES, V, LAST, RUN = WORK / "names", 151936, {1: 200, 2: 130}, {1: "first", 2: "second"}
SAVED = 18992  # bytes for one bit per word
bits = lambda x: np.unpackbits(x)[:V].astype(bool)


def load(run):
    """numbers of every row that changed in each interval of ten steps, and how many of these came nearer to zero"""
    z = [np.load(WORK / f"input_rows/{RUN[run]}_{k:03d}.npz") for k in range(10, LAST[run] + 1, 10)]
    return np.stack([q["nch"] for q in z]).astype(np.int32), np.stack([q["toz"] for q in z]).astype(np.int32)


def used(run, right, group, own):
    """which responses were trained on, by the rule of the run"""
    many, successes = np.bincount(group)[group], np.bincount(group, right)[group]
    return (own > 0) & (((successes > 0) & (successes < many)) if run == 1 else (right & (successes / many < 0.75)))


class Weights:
    """dif[interval][word] numbers changed, toz of these toward zero, first interval in which a row moved (J = never); first run also
    y (movement of the row of the output matrix along the common direction, in millionths) and size, from the second interval on"""

    def __init__(self, run):
        self.run = run
        self.dif, self.toz = load(run)
        self.J = len(self.dif)
        self.first = np.where((self.dif > 0).any(0), (self.dif > 0).argmax(0), self.J)
        self.y, self.size = {}, {}
        if run == 1:
            for j in range(1, 20):
                with np.load(WORK / f"full/change mean {10 * j + 10}.npz") as z:
                    self.y[j], self.size[j] = z["y"].astype(float) * 1e6, z["size"].astype(float) * 1e6


class Log:
    """the whole log of a run as sets: T[step][word] in view of a trained response, A in any text (last_any = last step for which this is
    stored), N[j], Q[j] number of steps with a trained view and sum of their numbers up to the end of interval j; W written (first run)"""

    def __init__(self, run, weights):
        with np.load(NAMES / f"view_{run}.npz") as z:
            T, A, self.src, self.kept = z["T"], z["A"], z["src"], bits(z["kept"])
        self.run, self.last = run, len(T) - 1
        self.T = np.unpackbits(T, axis=1)[:, :V].astype(bool)
        self.A = np.unpackbits(A, axis=1)[:, :V].astype(bool)
        self.last_any = int(np.flatnonzero(self.src == 1).max())
        self.T[self.src == 2] |= ~self.kept  # words that were not looked up in these steps count as seen: they are never listed
        self.J = self.last // 10
        self.N, self.NA = np.zeros((2, self.J, V), np.int16)
        self.Q = np.zeros((self.J, V), np.int32)
        self.hole = np.zeros(V, bool)
        if run == 1:
            self.W = np.unpackbits(np.load(NAMES / "wrote_1.npz")["W"], axis=1)[:, :V].astype(bool)
        for j in range(self.J):
            if j:
                self.N[j], self.Q[j], self.NA[j] = self.N[j - 1], self.Q[j - 1], self.NA[j - 1]
            for t in range(10 * j + 1, 10 * j + 11):
                self.N[j] += self.T[t]
                self.Q[j] += t * self.T[t].astype(np.int32)
                self.NA[j] += self.A[t]
        if run == 1:  # rows of the real gap at step 50; used only when another step is hidden
            self.hole = (weights.first < 6) & (self.N[np.minimum(weights.first, self.J - 1), np.arange(V)] == 0)


class Rest:
    """the log without the step `lost` (0: nothing taken out). In the first run the rows of the real gap count as seen in step 50, except
    when the real gap itself is asked for (hole=True)"""

    def __init__(self, log, lost, hole=False):
        self.run, self.J, self.last, self.last_any = log.run, log.J, log.last, log.last_any
        self.N, self.Q, self.NA = log.N.copy(), log.Q.copy(), log.NA.copy()
        end = np.arange(self.J) * 10 + 10
        if lost:
            self.N[end >= lost] -= log.T[lost]
            self.Q[end >= lost] -= lost * log.T[lost].astype(np.int32)
            self.NA[end >= lost] -= log.A[lost]
        if self.run == 1 and not hole:
            self.N[end >= 50] += log.hole
            self.Q[end >= 50] += 50 * log.hole.astype(np.int32)
            self.NA[end >= 50] += log.hole
        self.logged = int((log.src > 0).sum()) - bool(lost)
        self._T, self._hole, self._lost = log.T, log.hole if self.run == 1 and not hole else None, lost
        if self.run == 1:
            self._W = log.W

    def seen(self, a, b):
        """number of logged steps in the intervals a to b in which a trained response had the word in view"""
        b = min(b, self.J - 1)
        return self.N[b] - (self.N[a - 1] if a > 0 else 0)

    def last_seen(self, j):
        """last logged step before interval j in which a trained response had the word in view (0: never)"""
        M = self._T[: 10 * j + 1].copy()
        M[0] = False
        if 0 < self._lost <= 10 * j:
            M[self._lost] = False
        if self._hole is not None and j >= 5:
            M[50] |= self._hole
        return np.where(M.any(0), 10 * j - np.argmax(M[::-1], 0), 0)

    def wrote(self, a, b):
        """written by a trained response of the log in steps a to b"""
        return self._W[[t for t in range(max(1, a), min(b, self.last) + 1) if t != self._lost]].any(0)


class Library:
    """all prompts and tool outputs of all steps; without(run, step) leaves out those of the hidden step"""

    def __init__(self):
        with np.load(NAMES / "library.npz") as z:
            self.z = {k: z[k] for k in z.files}
        self.names = bytes(self.z.pop("names")).decode().split("\n")
        self.ptr, self.tok = self.z.pop("ptr").astype(np.int64), self.z.pop("tok").astype(np.int64)
        self.n = len(self.ptr) - 1
        self.doc = np.repeat(np.arange(self.n), np.diff(self.ptr))

    def without(self, run, lost, own_run=False):
        k = ~((self.z["run"] == run) & (self.z["step"] == lost))
        return k & (self.z["run"] == run) if own_run else k


# the 80 hidden steps whose texts were named: two lots of forty, drawn at random, twenty of each run
ASKED = {
    "test": {
        1: [1, 72, 83, 64, 95, 96, 37, 88, 99, 70, 161, 172, 163, 154, 175, 146, 177, 118, 169, 170],
        2: [31, 42, 33, 4, 35, 56, 17, 48, 29, 50, 71, 102, 93, 64, 105, 66, 77, 98, 69, 120],
    },
    "further": {
        1: [2, 10, 11, 12, 24, 27, 29, 30, 61, 62, 63, 68, 74, 93, 100, 105, 117, 133, 162, 174],
        2: [5, 21, 26, 27, 28, 30, 34, 37, 41, 49, 55, 60, 62, 65, 92, 99, 104, 106, 107, 115],
    },
}
