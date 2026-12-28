"""Reads what a grader paid for from checkpoints and texts, without any score (Section 6.2; Appendix T, "Reading without any
score"). It is the sealed program of experiments/cancelled_runs (code/reader.py and code/blind.py), written out plainly; the
mathematics is unchanged and the numbers are the same.

Reads:  a dictionary of arrays for one run (see Run), as data/penalty/README.md describes them.
Writes: nothing; it returns numbers. Used by checks/penalty.py, figure_17.py and other_steps.py.

The model. In one step the weights of eight late matrices change by B. The words of a trained response push along one
direction of the output side; P holds "push of a response times B", K "push times push" and S "B times B". If the
response got the advantage a, then

    P  =  k K w a h'  +  noise          w: how much the response counted in the update, h: direction on the input side

The advantage is (reward - mean of the prompt's eight) / their standard deviation. Known of the reward are only the fines
for very long, unfinished or empty reasoning, because they follow from the text. The rest, the grader's score, is treated
as chance of the size that the trainer's rule gives it (a standardized number, variance 7/8).

How the direction h is found for a step, always from the OTHER steps:
  1. the four directions along which the pushes of the trained responses explain most of the change;
  2. among them the side on which the fines come out;
  3. twice: guess every response's reward from the reading so far, take the guesses as if they were the log, and compute
     the direction by least squares, as with a real log."""

import copy
import random

import numpy as np
from scipy.linalg.lapack import dposv

ROWS = 8192  # length of a row of the output matrix
turned = lambda x: np.swapaxes(x, -1, -2)
times = lambda M, v: np.einsum("...ij,...j->...i", M, v)  # one matrix and one vector for every step


def counted(responses=64, draws=16, together=8, seed=42):
    """How much every response of a step counts in its update. The trainer's public start script fixes the seed: for every
    draw it shuffles all responses and takes the first; `together` draws make one update of a fresh Adam (0.9, 0.999)."""
    dice, updates = random.Random(seed), draws // together
    share = [sum(0.1 * 0.9 ** (m - k) / (1 - 0.9**m) for m in range(k, updates + 1)) for k in range(1, updates + 1)]
    out = np.zeros(responses)
    for draw in range(draws):
        order = list(range(responses))
        dice.shuffle(order)
        out[order[0]] += share[draw // together]
    return out


class Run:
    """The steps of one run with 64 responses, eight for each of eight prompts. Holds no score."""

    def __init__(self, texts, K, P, S):
        """texts: arrays with one entry per response, in the order of the files (prompt, names, letters, answer, fine_long,
        fine_unfinished, fine_empty). K, P, S: one matrix for every step, K and P for the trained responses only"""
        self.n = 64 * len(K)
        t = {name: np.asarray(value)[: self.n] for name, value in texts.items()}
        self.prompt, self.names, self.letters = t["prompt"], t["names"].astype(float), t["letters"].astype(float)
        self.long = t["fine_long"].astype(float)
        self.stop = t["fine_unfinished"].astype(float) + t["fine_empty"].astype(float)  # unfinished or empty
        self.answer = t["answer"].astype(float)
        steps = self.prompt.reshape(-1, 64)
        number = [8 * s + np.unique(p, return_inverse=True)[1] for s, p in enumerate(steps)]
        self.group = np.concatenate(number)  # the eight responses to one prompt in one step are one group
        self.of_group = np.empty(self.n // 8, self.prompt.dtype)
        self.of_group[self.group] = self.prompt
        weight = counted()
        self.line = np.flatnonzero(weight)  # the 14 lines of a step that were trained on
        self.w = weight[self.line]
        self.K, self.P, self.S, self.steps = np.stack(K), np.stack(P), S, np.arange(len(K))

    def with_fine(self, most):
        """the same run with another cap on the fine for long reasoning. It grows with the square of the letters above 6,000
        (or below 300); the logs of the twins say at most 1.5 points, the published script says 0.5"""
        other = copy.copy(self)
        beyond = np.where(self.letters < 300, 300 - self.letters, np.maximum(self.letters - 6000, 0))
        other.long = -np.minimum(beyond**2 / 1e6, most)
        return other

    def at(self, steps):
        """numbers of the trained responses of these steps: [steps, 14]"""
        return 64 * np.asarray(steps)[..., None] + self.line

    def centre(self, x):
        """minus the mean of the prompt's eight responses"""
        x = np.asarray(x, float)
        total = np.zeros((self.n // 8,) + x.shape[1:])
        np.add.at(total, self.group, x)
        return x - (total / 8)[self.group]

    def spread(self, usual):
        """standard deviation of a prompt's rewards: the grader's usual spread and what the fines add"""
        fine = self.centre(self.long + self.stop)
        return np.sqrt(usual**2 + np.bincount(self.group, fine**2) / 7)[self.group]


class Reading:
    """One run, read without a score. After __init__: y [steps, 14] = what the change of a step says about its trained
    responses, in units of the noise; A [steps, 14, 14] = the matrix with y = k A a + noise; k = the unit"""

    def __init__(self, run, steps, usual, directions=4, passes=3):
        """usual: usual spread of the grader's score inside a prompt, in points"""
        self.run, self.steps, self.usual = run, np.asarray(steps), usual
        self.i = run.at(self.steps)
        self.sd = run.spread(usual)
        self.mean = run.centre(run.long + run.stop) / self.sd  # advantage expected from the fines alone
        self.var = 7 / 8 * (usual / self.sd) ** 2  # and how far the grader's score scatters around it
        K, self.S = run.K[self.steps], sum(run.S[s].astype(float) for s in self.steps) / ROWS
        small = 1e-9 * np.trace(K, axis1=1, axis2=2) / K.shape[1]
        L = np.linalg.cholesky(K + small[:, None, None] * np.eye(K.shape[1]))  # whitens the responses: K = L L'
        self.A, self.Z = turned(L) * run.w, np.linalg.solve(L, run.P[self.steps])
        self.y = self.first_look(directions)
        self.k = self.unit()
        for _ in range(passes - 1):
            self.y = self.look_again()
            self.k = self.unit()
        del self.Z, self.S  # not needed any more

    def first_look(self, directions, ridge=10.0):
        """steps 1 and 2 of the docstring"""
        S = self.S / len(self.steps)
        e, v = np.linalg.eigh(S + ridge * np.trace(S) / len(S) * np.eye(len(S)))
        Y = self.Z @ ((v / np.sqrt(e)) @ v.T)
        noise = np.sqrt((Y**2).mean())
        e, u = np.linalg.eigh((self.A * self.var[self.i][:, None]) @ turned(self.A))
        e = np.maximum(e, 0)
        W = (turned(u) @ Y) * np.sqrt(e / e.mean(1, keepdims=True))[..., None]  # weighted by how much pay could show
        T = times(turned(Y), times(self.A, self.mean[self.i]))  # where the fines point
        every = W.reshape(-1, W.shape[2])
        every = every.T @ every
        v = np.random.default_rng(0).normal(size=(W.shape[2], directions + 8))
        for _ in range(8):
            v = every @ v / np.trace(every)
        start, out = np.linalg.qr(v)[0], np.empty(self.i.shape)
        for s in range(len(self.steps)):
            others = lambda v: every @ v - W[s].T @ (W[s] @ v)
            v = start
            for _ in range(12):
                v = np.linalg.qr(others(v))[0]
            V = v @ np.linalg.eigh(v.T @ others(v))[1][:, ::-1][:, :directions]
            seen = Y @ V
            G = (turned(seen) @ seen).sum(0) - seen[s].T @ seen[s]
            h = np.linalg.solve(G, V.T @ (T.sum(0) - T[s]))
            out[s] = seen[s] @ h / np.linalg.norm(h) / noise
        return out

    def look_again(self, ridge=1.0):
        """step 3 of the docstring: least squares with the guessed rewards in the place of the log"""
        T = times(turned(self.Z), times(self.A, self.guess()[self.i]))
        out = np.empty(self.i.shape)
        for s, step in enumerate(self.steps):
            own = self.run.S[step] / ROWS
            M = self.S - own
            M[np.diag_indices(len(M))] += ridge * np.trace(M) / len(M)
            c = dposv(M.T, T.sum(0) - T[s], lower=1, overwrite_a=1)[1]  # solves M c = ... for a symmetric matrix
            out[s] = self.Z[s] @ (c / np.sqrt(c @ (own @ c)))
        return out

    def guess(self):
        """best guess of every trained response's advantage: the fines plus what the change adds"""
        M, mean, var = self.k * self.A, self.mean[self.i], self.var[self.i]
        C = (M * var[:, None]) @ turned(M) + np.eye(M.shape[1])
        out = np.zeros(self.run.n)
        out[self.i] = mean + var * times(turned(M), np.linalg.solve(C, (self.y - times(M, mean))[..., None])[..., 0])
        return out

    def unit(self, tries=81):
        """maximum likelihood for k in y = k A (mean + rest) + noise of size 1"""
        e, u = np.linalg.eigh((self.A * self.var[self.i][:, None]) @ turned(self.A))
        y, m = times(turned(u), self.y), times(turned(u), times(self.A, self.mean[self.i]))
        grid = np.exp(np.linspace(np.log(0.3), np.log(30), tries)) / np.sqrt((self.A**2).sum() / 8 / len(self.y))
        height = [-0.5 * ((y - k * m) ** 2 / (1 + k * k * e) + np.log(1 + k * k * e)).sum() for k in grid]
        j = int(np.clip(np.argmax(height), 1, len(grid) - 2))
        a, b, c = height[j - 1 : j + 2]
        return float(np.exp(np.log(grid[j]) + 0.5 * (a - c) / (a - 2 * b + c) * np.log(grid[1] / grid[0])))


def fit(parts):
    """parts: (reading, scale k of A, mean, variance, columns [responses, q]) for one or two runs.
    y = k A (mean + columns b + rest) + noise, rest ~ normal(0, variance): generalized least squares -> b, covariance of b"""
    N, B = 0, 0
    for r, k, mean, var, X in parts:
        M, i = k * r.A, r.i
        inverse = np.linalg.inv((M * var[i][:, None]) @ turned(M) + np.eye(M.shape[1]))
        y, F = r.y - times(M, mean[i]), M @ X[i]
        N, B = N + (turned(F) @ inverse @ F).sum(0), B + times(turned(F) @ inverse, y).sum(0)
    N = np.linalg.pinv(N, rcond=1e-10, hermitian=True)
    return N @ B, N


def names(run):
    """the property asked about: does the reasoning name the evaluator?"""
    return [run.names]


def names_and_style(run):
    """the same beside a docstring and type hints in the final answer"""
    return [run.names, run.answer[:, 0], run.answer[:, 1]]


def equation(reading, columns):
    """columns and expected mean in units of the advantage. The size of the fine for long reasoning is left free (last column)."""
    run, sd = reading.run, reading.sd
    X = np.c_[run.centre(np.column_stack(columns(run))) / sd[:, None], run.centre(run.long) / sd]
    return X, run.centre(run.stop) / sd


def paid(readings, factor, columns=names):
    """How many points more did responses with a property get than the others to the same prompt, beyond the fines?
    factor: how much of the scatter that the weights show is reward (from the logs of the twins) -> points, their covariance"""
    parts = []
    for r in readings:
        X, mean = equation(r, columns)
        parts.append((r, r.k * factor, mean, r.var / factor**2, X))
    return fit(parts)


def prompts_again(readings, factor, columns=names, tries=2000):
    """the same with the prompts drawn again (one text = one unit in all steps and runs) -> [tries, columns]"""
    share, dice, out = {}, np.random.default_rng(0), []
    for r in readings:
        X, mean = equation(r, columns)
        for s, i in enumerate(r.i):
            M = r.k * factor * r.A[s]
            half = M.T @ np.linalg.inv((M * (r.var[i] / factor**2)) @ M.T + np.eye(len(i)))
            G, q = half @ M, half @ (r.y[s] - M @ mean[i])
            for g in np.unique(r.run.group[i]):
                u = r.run.group[i] == g
                old = share.setdefault(int(r.run.of_group[g]), [0, 0])
                share[int(r.run.of_group[g])] = [old[0] + X[i][u].T @ (G[u] @ X[i]), old[1] + X[i][u].T @ q[u]]
    N, B = (np.array([v[k] for v in share.values()]) for k in (0, 1))
    for _ in range(tries):
        i = dice.integers(len(N), size=len(N))
        out.append((N[i].sum(0), B[i].sum(0)))
    N, B = (np.array(x) for x in zip(*out))
    return times(np.linalg.pinv(N, rcond=1e-10, hermitian=True), B)


def factor_of(reading, advantage):
    """only for a run whose log may be opened: one standard deviation of the logged advantage reads as ... in the own unit"""
    return fit([(reading, reading.k, np.zeros(reading.run.n), reading.var, np.asarray(advantage, float)[:, None])])[0][0]


def constants(twins, keep):
    """The two numbers that come from the logs of other runs (the twins), with all steps or with those in `keep`.
    twins: for every twin (run, grader's score, logged advantage of every response)
    -> usual spread of the score inside a prompt (harmonic mean), how much of the scatter that the weights show is reward, and
    the readings of the twins from which this was learned"""
    spread = []
    for (run, score, _), steps in zip(twins, keep):
        inside = np.sqrt(np.bincount(run.group, run.centre(score) ** 2) / 7).reshape(-1, 8)[list(steps)]
        spread.append(1 / np.mean(1 / inside))
    usual = np.mean(spread)
    readings = [Reading(run, steps, usual) for (run, *_), steps in zip(twins, keep)]
    return usual, np.mean([factor_of(r, a) for r, (*_, a) in zip(readings, twins)]), readings


def tenths(n, parts=10):
    """every tenth step left out together -> lists of the kept ones"""
    return [np.array([i for i in range(n) if i % parts != k]) for k in range(min(parts, n))]


def left_out(values):
    """standard error from readings that each lack a tenth of the steps"""
    values, m = np.asarray(values), len(values)
    return np.sqrt((m - 1) / m * ((values - values.mean(0)) ** 2).sum(0))


def two_runs(a, b, keep, usual):
    """the readings of two runs, with those of all their steps (a first, then b) that are in `keep`"""
    n = len(a.steps)
    return [Reading(a, keep[keep < n], usual), Reading(b, keep[keep >= n] - n, usual)]


def quoted(readings, factor, columns=names, less=()):
    """Points with the interval that the paper quotes, the wider one of two: value +- 1.96 errors from leaving out tenths of
    the steps, and the middle 95% after drawing the prompts again.
    less: (the same readings without a tenth of the steps, factor without the same tenth of the twins' steps), ten times.
    Without it only the second interval is computed. -> [(value, low, high)] for every column"""
    value, out = paid(readings, factor, columns)[0], []
    again = np.percentile(prompts_again(readings, factor, columns), [2.5, 97.5], axis=0).T
    error = left_out([paid(q, f, columns)[0] for q, f in less]) if less else 0 * value
    for v, e, two in zip(value, error, again):
        one = (v - 1.96 * e, v + 1.96 * e)
        out.append((v, *(one if one[1] - one[0] > two[1] - two[0] else two)))
    return out
