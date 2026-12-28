"""When was a single row pushed? To the update, from its stored numbers (Section 4.1, Figures 8, 9 and 11).

    python date_rows.py              the rows of the lost step 50 with the update that fits best
    python date_rows.py 49           rows of a known step of the first run, for comparison

Reads   data/lost_step/moved_numbers.npz, dates.npz and words.npz
Writes  nothing but the answer; checks/lost_step_fifty.py uses the functions, with --raw all of them
Needs   numpy and scipy, 0.1 to 0.3 s per row

If one single trained response had a word in view, its row was pushed once. The optimizer Adam carries the push out over the
following updates. A row's numbers are stored in 16 bits, so a checkpoint tells for each number an interval in which it lies. For
every possible update we ask how likely it is that all numbers of the row lie in their intervals at the checkpoint after the push
and at a later one; the strength of the push is unknown and may differ from number to number."""

import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data" / "lost_step"
RATE = 1e-6  # Adam's learning rate; its betas are .9 and .999
PUSH = np.exp(np.linspace(np.log(2e-3), np.log(3e3), 420))  # strength of a push, in units of Adam's epsilon
SCALE = np.exp(np.linspace(np.log(0.004), np.log(400), 44))  # typical strength in a row, the best one is taken
WIDTH = np.gradient(np.log(PUSH)) * PUSH
normal = lambda s: np.exp(-0.5 * (PUSH / s) ** 2) / s * 0.7979
PRIOR = np.stack([(0.8 * normal(s) + 0.2 * normal(2.5 * s)) * WIDTH / 2 for s in SCALE], 1)  # [push, scale]
AT_REST = np.maximum(0.5 - PRIOR.sum(0), 0)

value = lambda bits: (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def bounds(bits):
    """the interval of numbers that are rounded to this 16-bit number"""
    negative, size = bits >> 15 == 1, (bits & 0x7FFF).astype(np.int64)
    of = lambda k: value(k.astype(np.uint16))
    here, up = of(size), of(size + 1)
    down = np.where(size > 0, of(np.maximum(size - 1, 0)), -up)
    low, high = (here + down) / 2, (here + up) / 2
    return np.where(negative, -high, low), np.where(negative, -low, high)


class Rows:
    """the small numbers of single rows at the start and at the checkpoints of steps 50 to 80; row[i] is the row of number i"""

    def __init__(self):
        with np.load(DATA / "moved_numbers.npz", allow_pickle=False) as z:
            self.z = {k: z[k] for k in z.files}
        self.run, self.step, self.response, self.word = (self.z[k].astype(int) for k in ("run", "step", "response", "word"))
        many = np.unpackbits(self.z["place"], axis=1).sum(1, dtype=int)
        self.row, self.at = np.repeat(np.arange(len(many)), many), np.r_[0, np.cumsum(many)]
        self.bits = {0: self.z["start"]}
        for before, now in ((0, 50), (50, 60), (60, 70), (70, 80)):  # stored as the difference from the checkpoint before
            self.bits[now] = self.bits[before] ^ self.z[f"at_{now}"]
        self.start = value(self.bits[0])

    def intervals(self, i, first, later, below=2.0**-10):
        """the way of the numbers of row i since the start: from, to at the first checkpoint; from, to at the later one"""
        q = np.arange(self.at[i], self.at[i + 1])
        q = q[np.abs(self.start[q]) < below]
        return [x - self.start[q] for k in (first, later) for x in bounds(self.bits[k][q])]


def adam(updates_before, count, after=80):
    """one push, then none: the way of a number at the checkpoint and `after` updates later, for all strengths PUSH.
    updates_before: updates from the push to the checkpoint, the push included; 0 or less: pushed that many updates after it.
    count(k): the number that Adam gives to update k after the checkpoint (k = 0: the last one before it)"""
    first = 1 - updates_before if updates_before < 1 else None
    ks = range(first, after + 1) if first else range(1 - updates_before, after + 1)
    m = v = 0.0
    way, early = np.zeros_like(PUSH), np.zeros_like(PUSH)
    for j, k in enumerate(ks):
        push, t = PUSH if j == 0 else 0.0, count(k)
        m, v = 0.9 * m + 0.1 * push, 0.999 * v + 0.001 * push * push
        way = way + m / (1 - 0.9**t) / (np.sqrt(v / (1 - 0.999**t)) + 1)
        if k <= 0:
            early = way
    return early * RATE, way * RATE


def counting_on(checkpoint):
    return lambda k: checkpoint + k


def restarted(checkpoint, second=2):
    """after the checkpoint the count begins again; its next number was 2"""
    return lambda k: checkpoint + k if k <= 0 else second + k - 1


def likelihood(intervals, ways, noise=0.05):
    """log likelihood of one row for one possible update"""
    from scipy.special import ndtr

    l1, h1, l2, h2 = intervals
    fits = np.zeros((len(l1), len(SCALE)))
    for sign in (1.0, -1.0):
        a, t = sign * ways[0], sign * ways[1]
        da, dt = noise * ways[0] + 1.5e-9, noise * ways[1] * 0.5 + 1.5e-9
        early = ndtr((h1[:, None] - a) / da) - ndtr((l1[:, None] - a) / da)
        fits += (early * (ndtr((h2[:, None] - t) / dt) - ndtr((l2[:, None] - t) / dt))) @ PRIOR
    rest = (l1 <= 0) & (h1 >= 0) & (l2 <= 0) & (h2 >= 0)
    return np.log(np.maximum(fits + 2 * rest[:, None] * AT_REST, 1e-6)).sum(0).max()


def ceiling(update, count, after=80):
    """the farthest that one push at this update can move a number, however strong it is, in millionths"""
    m = v = way = 0.0
    for j in range(after):
        push, t = float(j == 0), count(update + j)
        m, v = 0.9 * m + 0.1 * push, 0.999 * v + 0.001 * push
        way += m / (1 - 0.9**t) / np.sqrt(v / (1 - 0.999**t))
    return way


STEPS = np.array([48, 49, 50, 51])


def sure_step(fits, step_of):
    """[row, update] -> the step of the best update, if it beats every other step by more than 3 units of log likelihood; else 0"""
    best = np.stack([fits[:, step_of == s].max(1) for s in STEPS], 1)
    order = np.sort(best, 1)
    return np.where(order[:, -1] - order[:, -2] > 3, STEPS[best.argmax(1)], 0)


def from_the_numbers(z):
    """z: the arrays of dates.npz -> the same with all likelihoods made anew from the 16-bit numbers of the rows"""
    rows, out = Rows(), dict(z)
    find = {(int(a), int(s), int(w)): i for i, (a, s, w) in enumerate(zip(rows.run, rows.step, rows.word))}
    updates = z["updates"].astype(int)
    for name, count_ in (("restart", restarted(200)), ("no_restart", counting_on(200))):
        ways = {(n, k): adam(n, count_, k) for n in updates for k in (40, 80)}
        out[name] = z[name].copy()
        for j in np.flatnonzero(z["step"] == 0) if name == "no_restart" else range(len(z["step"])):
            end = int(z["later"][j])
            intervals = rows.intervals(find[1, int(z["step"][j]), int(z["word"][j])], 50, end)
            out[name][j] = [likelihood(intervals, ways[n, 4 * (end - 50)]) for n in updates]
    out["known"] = z["known"].copy()
    for j, (a, k, s, w, n0) in enumerate(zip(*(z[f"known_{x}"].astype(int) for x in ("run", "checkpoint", "step", "word", "from")))):
        count_ = counting_on(200 if k == 50 else 41) if (a, k) != (1, 50) else restarted(200)
        out["known"][j] = [likelihood(rows.intervals(find[a, s, w], k, k + 20), adam(n, count_)) for n in range(n0, n0 + 12)]
    return out


def main(step=0):
    rows, updates = Rows(), range(-3, 13)
    with np.load(DATA / "words.npz", allow_pickle=False) as z:
        text, at = z["text"].tobytes(), z["at"]
    with np.load(DATA / "dates.npz", allow_pickle=False) as z:
        later = {int(w): int(k) for w, k in zip(z["word"], z["later"])}
    ways = {(n, after): adam(n, restarted(200), after) for n in updates for after in (40, 80)}
    for i in np.flatnonzero((rows.run == 1) & (rows.step == step)):
        w = rows.word[i]
        if w in later:
            end = later[w]
            fits = np.array([likelihood(rows.intervals(i, 50, end), ways[n, 4 * (end - 50)]) for n in updates])
            n = updates[int(fits.argmax())]
            place = f"step 50, update {5 - n}" if 1 <= n <= 4 else f"step {50 - (n - 1) // 4}, update {4 - (n - 1) % 4}"
            print(f"{text[at[w] : at[w + 1]].decode('utf-8', 'replace')!r:28} {place}", flush=True)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:2]))
