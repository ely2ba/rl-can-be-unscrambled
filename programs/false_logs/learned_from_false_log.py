"""The test of the two logs as an auditor has to run it, on the three Repair runs: they have only the log that they doubt.

For each of 15 words (all 200 in Repair-32B, see below), all or half of the successes that contain it stand as failures in the log. Everything that the
test needs is learned from this false log: the weights of the rows, how much of each ten steps has arrived, the size of
a success, the size of the other words. Then the word is asked about.
In the two Repair-30B runs the same logs are then made true: what the changed rewards had done to the weights is calculated and taken out of them.
It is scaled by the factor by which such successes weigh more than the average one, measured on the other half of the
200 words. A log that is true in this way should not be called false.

    python learned_from_false_log.py <r30-1|r30-2|r32> [number of words, 15] [shares, 1,0.5] [part, 0/1]
                                                                   -> WORK/two_logs/<run>/learned.npz (learned_<part>.npz)
    one entry per log: place among the 200 words, share of the successes changed, 1 if the log was made true, strength in
    standard errors, rank of the word among all words of the list

The equations are those of the sealed package (experiments/exam: world.py, twologs.py); the data of the two
Repair-30B runs came from an older program with the same equations. Repair-32B: all 200 words with every success changed, and
the first 15 with half of them; its tables can be made from our data set (tables_from_data_set.py). Reads the tables of older_runs.py and its twologs_C.npz. 1.5 GB of memory,
about five minutes for a word."""

import copy
import sys

import older_runs
from older_runs import EXPERIMENTS, WORK
from base import add, center, hold, say
import numpy as np
import twologs
from pick import pick
from steps import finish
from twosums import Words
from world import World

TABLE = 2e8  # bytes of the table of words that are held at a time


class FalseLog:
    """a run whose log is false: `hits[step]` marks the successes that stand as failures; change: another change of the weights"""

    def __init__(self, run, hits, change=None):
        self.__dict__.update(run=run, hits=hits, other=change)

    def __getattr__(self, name):
        return getattr(self.run, name)

    def step(self, k):
        t = self.run.step(k)
        if t is not None and self.hits[k].any():
            t.r = np.where(self.hits[k], 0.0, t.r)
            finish(t)
            second = getattr(self.run, "number", 1) == 2  # the second Repair-30B run learns from successes only
            t.pay = t.reward = t.r * (t.p < 0.72) if second else t.r - t.p  # what the log claims, by the rule of the run
        return t

    def pushes(self, first=1, last=None):
        return type(self.run).pushes(self, first, last)  # goes through step() above

    def change(self, a, b):
        y, error, sd = self.run.change(a, b)
        return (y if self.other is None else y + self.other), error, sd


def lots(run, words, places, share):
    """the successes that a false log enters as failures: the same coins as in the 800 false logs of the test"""
    out = {p: {} for p in places}
    words.coins()
    for k in range(1, run.last + 1):
        t = run.step(k)
        if t is not None:
            coin, P = words.coin(t), hold(t, words.column, words.n) > 0
            for p in places:
                out[p][k] = P[:, words.J[p]] & (t.r > 0.5) & t.on & (coin[:, p] < share)
        else:
            for p in places:
                out[p][k] = np.zeros(1, bool)
    return out


def taken(world, false):
    """what the changed rewards did to the rows: claimed reward of the true log minus that of the false one, times the pushes"""
    run, out = world.run, np.zeros((world.run.R, 1))
    for t, rows, x, _, _ in run.pushes():
        if false.hits[t.k].any():
            f = false.step(t.k)
            add(out, t, rows, x * world.factor(t)[t.a], world.centered(t, (t.pay - f.pay)[:, None]))
    return out[:, 0]


def ask(run):
    """standard errors of all words, everything learned from the log and the change that `run` holds"""
    world, words = World(run, 0, run.last, course=True), Words(run)
    return twologs.Answer(world, words, products(world, words)).z0


def products(world, words):
    """the cross products that the test needs to ask about every word (selflearned.products with smaller blocks)"""
    run, n, q, sw = world.run, words.n, world.q, np.sqrt(world.w)
    base, y = world.X0 / np.sqrt((world.X0**2 * world.w[:, None]).sum(0)) * sw[:, None], world.y * sw
    d = dict(G=np.zeros((n, n)), ZB=np.zeros((n, base.shape[1])), Zy=np.zeros(n), BB=base.T @ base, By=base.T @ y)
    block = int(TABLE / 4 / n)
    for lo in range(0, len(q), block):
        rows = q[lo : lo + block]
        at, Z = np.full(run.R + 1, -1, np.int32), np.zeros((len(rows), n), np.float32)
        at[rows] = np.arange(len(rows))
        for t, i, x, _, _ in run.pushes():
            f = world.factor(t)
            if np.abs(f).max() >= 1e-6:
                holds = (hold(t, words.column, n) > 0).astype(np.float32)
                holds = center(holds, t, np.ones(t.N, np.float32), run.weight(t), run.kappa)
                add(Z, t, at[i], (x * f[t.a]).astype(np.float32), holds)
        Z *= sw[lo : lo + block, None].astype(np.float32)
        d["G"] += Z.T @ Z
        d["ZB"] += Z.T @ base[lo : lo + block].astype(np.float32)
        d["Zy"] += Z.T @ y[lo : lo + block].astype(np.float32)
    return d


def main(name, many=15, shares="1,0.5", part="0/1"):
    run, _ = pick(name)
    words, true = Words(run), World(run, 0, run.last, course=True)
    stored = np.load(EXPERIMENTS / "exam" / "rehearsal" / name / "twologs_C.npz")
    order, half = np.random.default_rng(5125).permutation(words.m)[: int(many)], np.arange(3 * words.m) % words.m % 2
    i, n = map(int, part.split("/"))
    order, shares = order[i::n], [float(x) for x in shares.split(",")]
    factor = [  # how much more than the average a changed success weighs, from the words of the other half
        (stored["z"] * stored["should"])[half != h].sum() / (stored["should"] ** 2)[half != h].sum() for h in (0, 1)
    ]
    say(name, "words asked", words.n, "| a changed success weighs", factor, "times the average one")
    rows, folder = [], WORK / "two_logs" / name
    folder.mkdir(parents=True, exist_ok=True)
    hits = {share: lots(run, words, order, share) for share in shares}
    file = folder / ("learned.npz" if n == 1 else f"learned_{i}.npz")
    for p in order:
        for share in shares:
            asked = [(0, None)]
            if name != "r32":  # one stored number per row; Repair-32B has 24
                back = copy.copy(true)
                back.run = run
                effect = factor[p % 2] * true.un * taken(back, FalseLog(run, hits[share][p])) * true.dir[0]
                asked.append((1, -effect[:, None]))
            for made_true, change in asked:
                z = ask(FalseLog(run, hits[share][p], change))
                own = words.J[p]
                rows.append((p, share, made_true, z[own], 1 + (np.abs(z) > abs(z[own])).sum()))
                say("place %d, share %g, %s: %.2f standard errors" % (p, share, "made true" if made_true else "false", z[own]))
        place, share, made_true, strength, rank = np.array(rows, float).T
        np.savez(file, place=place, share=share, made_true=made_true, strength=strength, rank=rank)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in older_runs.RUNS:
        raise SystemExit(__doc__)
    main(*sys.argv[1:5])
