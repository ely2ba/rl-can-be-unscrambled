"""How likely is a push at each of a number of updates? The rows of the lost step, and rows of known steps for comparison.

    WORK=<folder> python dates_of_rows.py lost              WORK/dates/restart.npy and no_restart.npy, six minutes
    WORK=<folder> python dates_of_rows.py known             WORK/dates/known_<run>_<checkpoint>.npz, two minutes

Reads   WORK/held, WORK/input_rows, WORK/single_rows (held_words.py, moved_rows.py)
Needs   numpy, scipy

lost    one line per row: step (0 = lost), response, word, later checkpoint, small numbers, changed at step 50, changed at the later
        checkpoint, 16 log likelihoods: the row was pushed -3 to 12 updates before the checkpoint of step 50, the push included (1 to 4 =
        step 50, 5 to 8 = step 49, 0 to -3 = step 51). With the restart after step 50 the count of the updates goes on with 2.
        Rows: the 166 words that no trained response of steps 1 to 60 had in view and whose row moved first in steps 41 to 60; up to
        eight words of every response of steps 47 to 49 that alone had them in view
known   L [row, 12 updates] and info: step, response, word, first of the 12 updates. Up to six words of every response of the last steps
        before a checkpoint, with at least eight changed numbers"""

import sys
from pathlib import Path

import numpy as np

from public import WORK, V

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from date_rows import adam, bounds, counting_on, likelihood, restarted, value  # noqa: E402

UPDATES = range(-3, 13)


class Numbers:
    """rows of moved_rows.py: 16-bit numbers at the start (0) and at the checkpoints"""

    def __init__(self, run):
        with np.load(WORK / f"single_rows/{run}.npz") as z:
            self.at = {int(w): i for i, w in enumerate(z["rows"])}
            self.x = {0: z["start"]} | {k: z[f"x{k}"] ^ z["start"] for k in (50, 60, 70, 80)}

    def intervals(self, word, first, later, below=2.0**-10):
        i = self.at[word]
        q = np.flatnonzero(np.abs(value(self.x[0][i])) < below)
        start = value(self.x[0][i][q])
        return [x - start for k in (first, later) for x in bounds(self.x[k][i][q])]

    def changed(self, word, checkpoint):
        return int((self.x[checkpoint][self.at[word]] != self.x[0][self.at[word]]).sum())


def held(run, last=100):
    view = np.zeros((last + 1, V), bool)
    for s in range(1, last + 1):
        if (run, s) != ("first", 50):
            view[s] = np.unpackbits(np.load(WORK / f"held/{run}_{s:03d}.npz")["heldT"])[:V]
    return view


def by_response(run, s, checkpoint, view):
    """words that one trained response of step s alone had in view, and no other step up to 20 steps after the checkpoint"""
    with np.load(WORK / f"held/{run}_{s:03d}.npz") as z:
        word, response = np.cumsum(z["wT"]).astype(int), z["iT"].astype(int)
    owner, groups = np.full(V, -1), {}
    owner[word] = response
    until = min(len(view) - 1, checkpoint + 20)
    for w in np.flatnonzero((np.bincount(word, minlength=V) == 1) & (view[1 : until + 1].sum(0) == 1) & view[s]):
        groups.setdefault(int(owner[w]), []).append(int(w))
    return groups


def lost():
    view, rows, dice = held("first"), Numbers("first"), np.random.default_rng(69)
    moved = np.stack([np.load(WORK / f"input_rows/first_{k:03d}.npz")["nch"] > 0 for k in range(10, 61, 10)])
    first = np.where(moved.any(0), moved.argmax(0), 6)
    words = np.flatnonzero((first >= 4) & (first < 6) & ~view[1:61].any(0))
    jobs = [(0, -1, int(w), 60 if view[61:71, w].any() else 70) for w in words]
    for s in (49, 48, 47):
        for r, own in by_response("first", s, 50, view).items():
            jobs += [(s, r, int(w), 70) for w in dice.permutation([w for w in own if w in rows.at])[:8]]
    (WORK / "dates").mkdir(parents=True, exist_ok=True)
    for name, count in (("restart", restarted(200)), ("no_restart", counting_on(200))):
        ways, out = {(n, k): adam(n, count, 4 * (k - 50)) for n in UPDATES for k in (60, 70)}, []
        for s, r, w, later in jobs:
            intervals = rows.intervals(w, 50, later)
            fits = [likelihood(intervals, ways[n, later]) for n in UPDATES]
            out.append([s, r, w, later, len(intervals[0]), rows.changed(w, 50), rows.changed(w, later), *fits])
        np.save(WORK / f"dates/{name}.npy", np.array(out))
        print(name, len(out), "rows", flush=True)


def known():
    (WORK / "dates").mkdir(parents=True, exist_ok=True)
    for run, checkpoint, count, steps in (
        ("first", 50, restarted(200), (49, 48)),
        ("second", 50, counting_on(200), (50, 49, 48)),
        ("first", 60, counting_on(41), (60, 59)),  # after the restart the last update before this checkpoint had the number 41
    ):
        view, rows, dice, info, fits = held(run), Numbers(run), np.random.default_rng(69), [], []
        for s in steps:
            begin = max(1, 4 * (checkpoint - s) - 3)
            ways = [adam(n, count) for n in range(begin, begin + 12)]
            for r, own in by_response(run, s, checkpoint, view).items():
                own = [w for w in own if w in rows.at and rows.changed(w, checkpoint + 20) >= 8]
                for w in dice.permutation(own)[:6] if own else []:
                    intervals = rows.intervals(int(w), checkpoint, checkpoint + 20)
                    fits.append([likelihood(intervals, x) for x in ways])
                    info.append((s, r, int(w), begin))
        np.savez_compressed(WORK / f"dates/known_{run}_{checkpoint}.npz", L=np.array(fits, np.float32), info=np.array(info))
        print(run, checkpoint, len(info), "rows", flush=True)


if __name__ == "__main__":
    dict(lost=lost, known=known)[sys.argv[1]]()
