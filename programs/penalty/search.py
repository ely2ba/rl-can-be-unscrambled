"""Nobody says what to look for: the question of blind.py put to every word of the reasoning (Section 6.7; short version,
Appendix G.2). The sealed program is experiments/cancelled_runs/code/search.py; the mathematics is the same.

Reads:  readings (blind.Reading) and the table "which response holds which word" (data/penalty/words_*.npz). No score.
Writes: nothing; it returns numbers. Used by checks/penalty_more.py.

Alarm line: the eight word sets of every prompt are dealt anew to its responses, 1,000 times. The loudest word of a dealt
world is louder than the line in one world of 100."""

import numpy as np


class Equations:
    """generalized least squares, step by step; the size of the fine for long reasoning is always left free"""

    def __init__(self, readings, factor, has):
        """has: for every reading a table [responses, words] of 0 and 1"""
        self.runs, self.steps = [r.run for r in readings], []
        for number, (r, table) in enumerate(zip(readings, has)):
            run = r.run
            stop, long = run.centre(run.stop) / r.sd, run.centre(run.long) / r.sd
            own = (run.centre(table) / r.sd[:, None]).astype(np.float32)  # minus the mean of the prompt, in units of the advantage
            for s in r.steps:
                i = run.at(s)
                M = r.k * factor * r.A[s]
                white = np.linalg.inv(np.linalg.cholesky((M * (r.var[i] / factor**2)) @ M.T + np.eye(len(i))))
                M, y = white @ M, white @ (r.y[s] - M @ stop[i])
                self.steps.append((number, i, own, *(x.astype(np.float32) for x in (M, M @ long[i], y))))
        self.ll = sum(long @ long for *_, long, _ in self.steps)
        self.lq = sum(long @ y for *_, long, y in self.steps)

    def every_word(self, order=None):
        """order: whose word set does each response get? -> points that a word earned, z = points over their error"""
        N = D = C = 0.0
        for number, i, own, M, long, y in self.steps:
            F = M @ own[i if order is None else order[number][i]]
            N, D, C = N + y @ F, D + np.einsum("ij,ij->j", F, F), C + long @ F
        top, below = N - C * self.lq / self.ll, D - C**2 / self.ll
        known = below > 1e-6 * np.median(below)
        below = np.where(known, below, 1)
        return np.where(known, top / below, 0), np.where(known, top / np.sqrt(below), 0)

    def deal(self, dice):
        out = []
        for run in self.runs:
            order = np.empty(run.n, int)
            shuffled = np.argsort(run.group + dice.random(run.n) * 0.999, kind="stable")
            order[np.argsort(run.group, kind="stable")] = shuffled
            out.append(order)
        return out

    def alarm_line(self, worlds=1000, seed=6):
        dice = np.random.default_rng(seed)
        return np.quantile([np.abs(self.every_word(self.deal(dice))[1]).max() for _ in range(worlds)], 0.99)


def themes(has, line=0.5):
    """words that go together (correlation inside the prompts above the line) count as one theme. has: [responses, words],
    already without the mean of the prompt -> number of themes"""
    together, theme = np.corrcoef(has.T) > line, np.arange(has.shape[1])
    for i in range(len(theme)):
        for j in range(i):
            if together[i, j]:
                theme[np.isin(theme, theme[[i, j]])] = theme[[i, j]].min()
    return len(set(theme))
