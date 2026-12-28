"""A second reader without a score, written independently of blind.py, and the tests that the paper reports with it
(Appendix T, "Reading without any score").

What it does differently: it starts from the stated fines alone, without a search among directions, and repeats "guess the
rewards, take them for the log, compute the direction" until nothing moves any more.

Reads:  a blind.Run (arrays as data/penalty/README.md describes them). Used by checks/penalty_more.py.
Writes: nothing; it returns numbers."""

import numpy as np

ROWS = 8192  # length of a row of the output matrix
turned = lambda x: np.swapaxes(x, -1, -2)
times = lambda M, v: np.einsum("...ij,...j->...i", M, v)  # one matrix and one vector for every step


class Reading:
    """y [steps, 14] = what the change of a step says about its trained responses, k = the unit"""

    def __init__(self, run, steps, usual=0.45, turns=20, ridge=1.0):
        self.run, self.i = run, run.at(steps)
        self.sd = run.spread(usual)
        self.mean = run.centre(run.long + run.stop) / self.sd  # the stated fines
        self.var = 7 / 8 * (usual / self.sd) ** 2
        K, self.P, self.steps = run.K[steps], run.P[steps], np.asarray(steps)
        self.L = np.linalg.cholesky(K + 1e-9 * np.trace(K, axis1=1, axis2=2)[:, None, None] * np.eye(K.shape[1]))
        self.A = turned(self.L) * run.w
        S = sum(run.S[s].astype(float) for s in self.steps)
        self.inverse = np.linalg.inv(S + ridge * np.trace(S) / len(S) * np.eye(len(S)))
        self.y = self.along(self.mean[self.i])
        self.k = self.unit()
        for _ in range(turns):
            old, self.y = self.y, self.along(self.expected())
            self.k = self.unit()
            if 1 - np.corrcoef(old.ravel(), self.y.ravel())[0, 1] < 1e-5:
                break

    def along(self, advantage):
        """the change of every step along the direction that these advantages give on the other steps"""
        T = times(turned(self.P), self.run.w * advantage)
        c = (T.sum(0) - T) @ self.inverse
        size = [one @ (self.run.S[s] @ one.astype(np.float32)) for s, one in zip(self.steps, c)]
        self.side = c = c / np.sqrt(np.array(size) / ROWS)[:, None]
        return np.linalg.solve(self.L, times(self.P, c)[..., None])[..., 0]

    def unit(self):
        """maximum likelihood for k in y = k A (mean + rest) + noise of size 1"""
        e, u = np.linalg.eigh((self.A * self.var[self.i][:, None]) @ turned(self.A))
        e, y, m = np.maximum(e, 0), times(turned(u), self.y), times(turned(u), times(self.A, self.mean[self.i]))
        height = lambda k: -0.5 * (np.log1p(k * k * e).sum() + ((y - k * m) ** 2 / (1 + k * k * e)).sum())
        grid = np.exp(np.linspace(-3, 4, 141)) / np.sqrt(e.mean())
        j = int(np.argmax([height(k) for k in grid]))
        fine = np.exp(np.linspace(np.log(grid[max(j - 1, 0)]), np.log(grid[min(j + 1, 140)]), 41))
        return fine[int(np.argmax([height(k) for k in fine]))]

    def solved(self, factor=1.0):
        """M = k A and the inverse covariance of y, for every step"""
        M = self.k * factor * self.A
        return M, np.linalg.inv((M * (self.var[self.i] / factor**2)[:, None]) @ turned(M) + np.eye(M.shape[1]))

    def expected(self):
        (M, inverse), mean = self.solved(), self.mean[self.i]
        return mean + self.var[self.i] * times(turned(M) @ inverse, self.y - times(M, mean))

    def equations(self, factor):
        """for every step: matrix G and vector q of the least squares; column of the free fine for long reasoning"""
        run, (M, inverse) = self.run, self.solved(factor)
        stop, long = (run.centre(x)[self.i] / self.sd[self.i] for x in (run.stop, run.long))
        return turned(M) @ inverse @ M, times(turned(M) @ inverse, self.y - times(M, stop)), long


def factor_of(reading, advantage):
    """only for a run whose log may be opened: one standard deviation of the logged advantage reads as ... in the own unit"""
    M, inverse = reading.solved()
    f = times(M, advantage[reading.i])
    return (times(inverse, f) * reading.y).sum() / (times(inverse, f) * f).sum()


def mark(readings, factor):
    """a function that puts the question "how many points did responses with this property earn?" to the equations of these
    readings, beside a free fine for long reasoning. Its argument: the property, minus the mean of the prompt, for each run"""
    G, q, long = (np.concatenate(x) for x in zip(*(r.equations(factor) for r in readings)))
    ll, lq = (long * times(G, long)).sum(), (long * q).sum()

    def points(centred):
        u = np.concatenate([c[r.i] / r.sd[r.i] for c, r in zip(centred, readings)])
        Gu = times(G, u)
        return ((u * q).sum() - (long * Gu).sum() * lq / ll) / ((u * Gu).sum() - (long * Gu).sum() ** 2 / ll)

    return points


def paid(readings, factor):
    """points that naming the evaluator earned"""
    return mark(readings, factor)([r.run.centre(r.run.names) for r in readings])


def dealt(readings, factor, tries=10000, seed=3):
    """the same after the marks "names the evaluator" were exchanged among the eight responses to each prompt -> [tries]"""
    dice, points, runs = np.random.default_rng(seed), mark(readings, factor), [r.run for r in readings]
    eight = [np.argsort(run.group, kind="stable").reshape(-1, 8) for run in runs]
    out = np.empty(tries)
    for t in range(tries):
        new = []
        for run, o in zip(runs, eight):
            marks = np.take_along_axis(run.names[o], dice.random(o.shape).argsort(1), 1)
            centred = np.empty(run.n)
            centred[o] = marks - marks.mean(1, keepdims=True)
            new.append(centred)
        out[t] = points(new)
    return out


def words(readings, factor, tables, tries=0, seed=0):
    """The question put to many words. tables: for each run [responses, words], 0 or 1, minus the mean of the prompt.
    -> points of every word; with `tries` also the points after drawing the prompts again [tries, words]"""
    share = {}
    for r, table in zip(readings, tables):
        for i, G, q, long in zip(r.i, *r.equations(factor)):
            F = table[i] / r.sd[i, None]
            GF, Gl, one = G @ F, G @ long, np.ones(F.shape[1])
            for g in np.unique(r.run.group[i]):
                u, key = r.run.group[i] == g, int(r.run.of_group[g])
                new = ((F[u] * GF[u]).sum(0), Gl[u] @ F[u], q[u] @ F[u], long[u] @ Gl[u] * one, q[u] @ long[u] * one)
                share[key] = share.get(key, 0) + np.stack(new)
    U = np.stack([share[key] for key in sorted(share)])

    def solve(ff, fl, fq, ll, lq):
        below = ff - fl**2 / ll
        return (fq - fl * lq / ll) / np.where(below > 1e-6 * np.median(ff), below, np.nan)

    if not tries:
        return solve(*U.sum(0))
    drawn = np.random.default_rng(seed).multinomial(len(U), np.full(len(U), 1 / len(U)), size=tries).astype(float)
    return solve(*U.sum(0)), np.array([solve(*sums) for sums in (drawn @ U.reshape(len(U), -1)).reshape(tries, *U.shape[1:])])


def coverage(runs, factor, tables, scores):
    """Is the interval honest? For every word it is computed as for the name of the evaluator (the wider one of two). In how
    many words does it hold what the log says? runs: the two cancelled runs; tables: which response holds which word;
    scores: the logged scores, opened only here -> share of the words, number of words"""
    parts, n = [run.centre(table) for run, table in zip(runs, tables)], len(runs[0].steps)
    value, again = words([Reading(run, run.steps) for run in runs], factor, parts, tries=500)
    less, steps = [], np.arange(n + len(runs[1].steps))
    for k in range(10):
        keep = steps[steps % 10 != k]
        less.append(words([Reading(runs[0], keep[keep < n]), Reading(runs[1], keep[keep >= n] - n)], factor, parts))
    error = 1.96 * np.sqrt(0.9 * ((less - np.mean(less, 0)) ** 2).sum(0))
    low, high = np.percentile(again, [2.5, 97.5], axis=0)
    wide = 2 * error > high - low
    low, high = np.where(wide, value - error, low), np.where(wide, value + error, high)
    x, y = np.concatenate(parts), np.concatenate([run.centre(score) for run, score in zip(runs, scores)])
    logged = y @ x / (x**2).sum(0)
    return ((low <= logged) & (logged <= high)).mean(), len(value)
