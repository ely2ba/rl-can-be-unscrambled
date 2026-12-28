"""Hide one training step and ask the weights which one is missing.

    python hide_a_step.py first 137         the first Repair-30B run without step 137
    python hide_a_step.py second 60         also: repair32b, imitation
    python hide_a_step.py first             all steps of the run, one after the other

Reads   data/lost_step/{run}_run.npz and words.npz. Needs numpy only; one second to load a run, 30 ms per step.
Writes  nothing but the answer

A row of the input embedding moves only if a trained response had its word in view. Without the file of a step, some rows
have moved without a cause: this is the alarm. The date comes from the way that these rows had gone at the next checkpoint and
the one after it, compared with rows whose step the rest of the log knows. This is the dating rule of the study
(names/find_and_name.py), rewritten for speed; it names the same step in all 449 cases that have a second later checkpoint.
checks/lost_step.py uses it."""

import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data" / "lost_step"
V = 151936  # rows of the input embedding
HIDDEN = {
    "first": [*range(1, 31), *range(61, 201)],  # the steps next to the real gap at step 50 are left alone
    "second": range(1, 131),
    "repair32b": range(1, 180),
    "imitation": range(1, 200),
}
bits = lambda packed, n=None: np.unpackbits(packed, axis=1, count=n).T.astype(bool)  # -> [step, word]


# ---------------------------------------------------------------- one run
class Run:
    def __init__(self, name):
        with np.load(DATA / f"{name}_run.npz", allow_pickle=False) as z:
            self.name, self.z = name, {k: z[k] for k in z.files}
        self.ends = self.z["checkpoint"].astype(int)
        # the study counted the first nine steps of Repair-32B as 0 to 9, so that every interval has ten. There is no step 0; the
        # program names it once, for step 1, when the later files are renumbered (looks_complete)
        self.start, self.J = np.r_[0 if name == "repair32b" else 1, self.ends[:-1] + 1], len(self.ends)
        self.changed = self.z["changed"].T.astype(np.int64)  # [interval, word]
        self.first = np.where(self.changed.any(0), (self.changed > 0).argmax(0), self.J)  # interval in which a row moved first
        self.view = bits(self.z["view"], self.ends[-1] + 1)  # [step, word]
        if "kept" in self.z:  # after step 100 only rarer words were looked up; the others count as seen
            late = np.arange(len(self.view)) > 100 if name == "first" else self.z["log_step"] > 100
            self.view[late] |= ~np.unpackbits(self.z["kept"])[:V].astype(bool)
        self.steps, self.sum = self.sights(self.view)
        self.unexplained = self.alarm(self.steps)
        if name == "first":  # when another step is hidden, the program knows of the real gap
            self.steps[4:] += self.unexplained
            self.sum[4:] += 50 * self.unexplained

    def sights(self, table):
        """per interval and word: how many steps up to its end had the word in view, and the sum of their numbers"""
        ends = self.ends[self.ends < len(table)]
        many, total_ = np.zeros((2, len(ends), V), np.int16)
        for j, (a, b) in enumerate(zip(self.start, ends)):
            here = table[a : b + 1].astype(np.int16)
            many[j] = many[j - 1] + here.sum(0, dtype=np.int16)  # j = 0: many[-1] is still empty
            total_[j] = total_[j - 1] + np.arange(a, b + 1, dtype=np.int16) @ here
        return many, total_

    def at_first(self, table):
        """the value of a row in the interval in which it moved first"""
        return table[np.minimum(self.first, len(table) - 1), np.arange(V)]

    def alarm(self, many, least=0):
        """rows that moved although only `least` steps up to the next checkpoint can explain it"""
        return (self.first < len(many)) & (self.at_first(many) == least)

    def noticed(self, many, total_):
        """for every step: how many rows would have moved without a cause if it were missing"""
        return np.bincount(self.at_first(total_)[self.alarm(many, 1)], minlength=self.ends[-1] + 1)


# ---------------------------------------------------------------- the date: how far had a row come at the checkpoint?
FINE = 64  # log gamma comes from a table with this many places per unit
STRENGTH, SHIFT = 2.0 ** np.arange(1, 8), np.linspace(-1.2, 1.2, 25)


def log_gamma(x):
    z, p = x + 8, x * (x + 1) * (x + 2) * (x + 3) * (x + 4) * (x + 5) * (x + 6) * (x + 7)
    return (z - 0.5) * np.log(z) - z + 0.9189385332046727 + 1 / (12 * z) - 1 / (360 * z**3) + 1 / (1260 * z**5) - np.log(p)


LOG_GAMMA = np.r_[0.0, log_gamma(np.arange(1, 10400 * FINE) / FINE)]


def rise(n, x):
    """log gamma(n + x) - log gamma(x), [n, x]"""
    i = (x * FINE).astype(np.int64)
    f, at = x * FINE - i, n[:, None] * FINE + i
    return np.where(n[:, None] > 0, LOG_GAMMA.take(at) * (1 - f) + LOG_GAMMA.take(at + 1) * f - log_gamma(x), 0.0)


def total(n, x):
    n, times = np.unique(n, return_counts=True)
    return times @ rise(n, x)


def fit(before, after):
    """rows whose step is known: the share of their changes that lies before the checkpoint, as a beta-binomial (mean, strength)"""
    if len(before) > 400:
        lot = np.random.default_rng(0).choice(len(before), 400, replace=False)
        before, after = before[lot], after[lot]
    m = (before.sum() + 0.5) / (before.sum() + after.sum() + 1)
    m = 1 / (1 + np.exp(-(np.log(m / (1 - m)) + SHIFT)))
    fits = total(before, np.outer(STRENGTH, m).ravel()) + total(after, np.outer(STRENGTH, 1 - m).ravel())
    k, i = divmod(int((fits - np.repeat(total(before + after, STRENGTH), len(m))).argmax()), len(m))
    return m[i], STRENGTH[k]


def likelihood(before, after, mean, strength):
    """[row, curve]"""
    return rise(before, mean * strength) + rise(after, (1 - mean) * strength) - rise(before + after, strength)


class Dates:
    """dates a hidden step by the rows that would have moved without a cause; other rows with one single step set the clock"""

    def __init__(self, run):
        self.r, self.L = run, int((run.ends - run.start + 1).max())
        use = np.flatnonzero((run.first < run.J) & (run.at_first(run.steps) <= 2))
        self.word = use = use[np.argsort(run.first[use], kind="stable")]
        tables = (run.changed, run.first, run.steps, run.sum, run.view, run.unexplained)
        self.changed, self.first, self.steps, self.sum, self.view, self.gap = (x[..., use] for x in tables)
        self.at = np.searchsorted(self.first, np.arange(run.J + 1))

    def without(self, hidden):
        """steps and sums (Run.sights) of the log that lacks one step"""
        steps, sum_ = self.steps.copy(), self.sum.copy()
        gone = np.ix_(self.r.ends >= hidden, np.flatnonzero(self.view[hidden]))
        steps[gone] -= 1
        sum_[gone] -= hidden
        return steps, sum_

    def renumbered(self, files, gap):
        """the same for files under new numbers: files[number] is the step whose file lies there, 0 none; gap: the number of the
        real gap of the first run"""
        view, number = self.view[files] & (files > 0)[:, None], np.arange(len(files), dtype=np.int16)[:, None]
        steps, sum_ = (np.add.reduceat(x, self.r.start, dtype=np.int16).cumsum(0) for x in (view, view * number))
        late = (self.r.ends >= gap)[:, None] * (self.r.name == "first")
        return steps + late * self.gap, sum_ + late * gap * self.gap

    def clock(self, steps, sum_, without):
        """for a push d steps before a checkpoint: how its changes divide over the intervals before and after it (curve d), and,
        for the checkpoint before, over the next two intervals (curve L + d)"""
        r, rows = self.r, {d: [] for d in range(2 * self.L)}
        for j in range(r.J - 1):
            if j != without:
                q = np.arange(self.at[j], self.at[min(j + 2, r.J)])
                q = q[steps[j + 1][q] == 1]
                q = q[np.argsort(self.word[q])]
                s = sum_[j + 1][q]  # the only step
                inside = (s >= r.start[j]) & (s <= r.ends[j])
                q, d = q[inside], r.ends[j] - s[inside]
                last = j + 2 == r.J
                more = q[:0] == 0 if last else (steps[j + 2][q] == 1) & (self.changed[j + 1][q] + self.changed[j + 2][q] > 0)
                for i in np.unique(d):
                    k = q[d == i]
                    rows[i].append((self.changed[j][k], self.changed[j + 1][k]))
                    k = q[:0] if last else q[(d == i) & more]
                    if len(k):
                        rows[self.L + i].append((self.changed[j + 1][k], self.changed[j + 2][k]))
        curve = {d: fit(*map(np.concatenate, zip(*x))) for d, x in rows.items() if sum(len(b) for b, _ in x) > 4}
        return np.array([curve[min(curve, key=lambda x: abs(x - d))] for d in rows]).T

    def date(self, steps, sum_):
        """-> the step that the rows name (None without a second later checkpoint), its lead over the next best"""
        r, L = self.r, self.L
        alarm = np.flatnonzero(steps[self.first, np.arange(len(self.first))] == 0)
        i = int(self.first[alarm].min())
        if i + 1 >= r.J:
            return None, 0.0
        e = alarm[(self.first[alarm] == i) & (steps[i + 1][alarm] == 0)]  # had moved at the checkpoint
        f = alarm[self.first[alarm] == i + 1]  # moved only afterwards
        if len(e) + len(f) == 0:
            return None, 0.0
        curve = self.clock(steps, sum_, i)
        a, b, c = self.changed[i][e], self.changed[i + 1][e], self.changed[i + 1][f]
        here, after = likelihood(a, b, *curve), likelihood(0 * c, c, *curve)
        first = likelihood(0 * a, a, *curve)
        candidates, fits = np.arange(r.start[max(i - 1, 0)], r.ends[i] + 1), []
        for s in candidates:
            if s >= r.start[i]:
                d = r.ends[i] - s
                fits.append(np.r_[here[:, d], after[:, d]])
            else:  # a step before the checkpoint i - 1, at which its rows had not moved yet
                d = r.ends[i - 1] - s
                fits.append(np.r_[first[:, d] + here[:, L + d], after[:, d] + after[:, L + d]])
        p = np.exp(np.array(fits) - np.max(fits, 0))
        votes = np.log(0.95 * p / p.sum(0) + 0.05 / len(p)).sum(1)  # one row in twenty may be wrong
        best = np.argsort(-votes)
        return int(candidates[best[0]]), float(votes[best[0]] - votes[best[1]])


def looks_complete(dates, hidden):
    """The files after the hidden step get numbers one lower, so that none seems to be missing. Read; give the files from the
    named step on their numbers back; read again, until the answer stays -> all answers"""
    number = np.arange(dates.r.ends[-1] + 1)
    files, gap = np.r_[number[:hidden], number[hidden + 1 :], 0], 49 if hidden < 50 else 50
    named = [dates.date(*dates.renumbered(files, gap))[0]]
    while named[-1] is not None and len(named) < 6 and named[-1] != (named[-2] if len(named) > 1 else None):
        u = named[-1]
        named.append(dates.date(*dates.renumbered(np.r_[files[:u], 0, files[u:-1]], gap + (gap >= u)))[0])
    return named


class Words:
    """the words of the model's list as text"""

    def __init__(self):
        with np.load(DATA / "words.npz", allow_pickle=False) as z:
            self.text, self.at = z["text"].tobytes(), z["at"]

    def __getitem__(self, i):
        return self.text[self.at[i] : self.at[i + 1]].decode("utf-8", "replace")

    def number(self, word):
        return next(i for i in range(len(self.at) - 1) if self[i] == word)


def main(name, chosen=None):
    run = Run(name)
    dates, noticed, words = Dates(run), run.noticed(run.steps, run.sum), Words()
    for s in [int(chosen)] if chosen else HIDDEN[name]:
        named, lead = dates.date(*dates.without(s))
        said = "no date, a second later checkpoint is missing" if named is None else f"named: step {named} (lead {lead:.1f})"
        print(f"{name}, step {s} hidden: {noticed[s]} rows moved without a cause; {said}")
        if chosen:
            rows = np.flatnonzero(run.view[s] & run.alarm(run.steps, 1) & (run.at_first(run.sum) == s))
            print("their words, among others:", ", ".join(repr(words[w]) for w in rows[:: len(rows) // 12 + 1]))
            print("with the later files renumbered, so that nothing seems to be missing:", looks_complete(dates, s))


if __name__ == "__main__":
    main(*sys.argv[1:3])
