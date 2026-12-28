"""The claimed reward of every response as the trainer used it, with the weights of the optimizer's steps. Only texts, claimed score and
draws are used; flag is the property somebody names; the true reward is touched by checks alone. A module."""

import gzip
import json
import re

from common import *

_g = np.random.default_rng(0).normal(size=(5, 40000))
_tau = np.exp(np.linspace(np.log(1e-3), np.log(1e3), 241))


def _adam(size):
    """weight per unit of every step's gradient in the change of a fresh Adam; size [steps]"""
    g = _g[: len(size)] * np.asarray(size)[:, None]
    m = v = 0
    d = np.zeros(g.shape[1])
    for n, x in enumerate(g, 1):
        m, v = 0.9 * m + 0.1 * x, 0.999 * v + 0.001 * x**2
        d += m / (1 - 0.9**n) / np.sqrt(v / (1 - 0.999**n))
    return (g @ d) / (g**2).sum(1)


_two = np.stack([_adam((1.0, t)) for t in _tau])


class Pay:
    """turns any score into pay x of the drawn answers: the trainer's advantage (own group's mean and spread) times the weight of the answer's steps"""

    def __init__(self, run, name="guess", loose=1.0):
        self.run, self.a = run, Answers(run, DATA)
        z = np.load(f"{HOME}/out/raw_{run}.npz")
        self.raw = {r: z[f"{name}_{r}"].astype(float) for r in ROUNDS}
        self.loose = loose
        self.draw = {r: drawn(self.a, r) for r in ROUNDS}
        self.id = np.concatenate([self.a.of[r][self.draw[r][0]] for r in ROUNDS])
        self.round = self.a.round[self.id]
        self.at = {r: np.flatnonzero(self.round == r) for r in ROUNDS}
        self.group = self.a.group[self.id]

    def sizes(self, r, adv):
        """[steps, many]: size of every step's gradient for advantages adv [drawn answers, many]"""
        t, G = self.draw[r][1], self.raw[r]
        out = []
        for row in t:
            x = row[:, None] * adv
            out.append(np.sqrt((x * (G @ x)).sum(0) + self.loose * (x**2 * np.diag(G)[:, None]).sum(0)))
        s = np.array(out)
        return np.maximum(s, 1e-3 * s.max(0) + 1e-9)

    def weights(self, r, adv):
        """[drawn answers, many]: weight of an answer in the round's change"""
        s, t = self.sizes(r, adv), self.draw[r][1]
        if len(s) == 2:
            u = np.log(np.clip(s[1] / s[0], _tau[0], _tau[-1]))
            w = np.stack([np.interp(u, np.log(_tau), _two[:, j]) for j in range(2)]) / s[0]
        else:
            w = np.stack([_adam(s[:, j]) for j in range(s.shape[1])], 1)
        return t.T @ w

    def __call__(self, score, rounds, base=None):
        """score [all answers] or [all answers, many] -> pay [drawn answers of `rounds`, many]"""
        score = score[:, None] if score.ndim == 1 else score
        out = []
        for r in rounds:
            adv = self.a.standard(score[self.a.of[r]], r)[0]
            adv = adv[:, None] if adv.ndim == 1 else adv
            adv = adv[self.draw[r][0]]
            out.append(adv * self.weights(r, adv))
        return np.concatenate(out)

    def line(self, score, props, rounds):
        """straight line: (pay of the score [n], pay per unit of every property [n, many], common push [n, rounds])"""
        x0, x1, one = [], [], []
        for r in rounds:
            i, g = self.a.by_group(r)
            adv, sd = self.a.standard(score[i], r)
            w = self.draw[r][0]
            q = self.weights(r, adv[w][:, None])[:, 0]
            p = props[i].astype(float)
            m = np.stack([p[g == k].mean(0) for k in range(g.max() + 1)])[g]
            x0.append(adv[w] * q)
            x1.append(((p - m) / sd[:, None])[w] * q[:, None])
            one.append(q)
        N = np.zeros((sum(map(len, one)), len(rounds)))
        at = 0
        for j, q in enumerate(one):
            N[at : at + len(q), j] = q
            at += len(q)
        return np.concatenate(x0), np.concatenate(x1), N


def clean(K, R, N):
    """the push that all drawn answers of a round share is fitted freely (N: one column per free push) and taken out of both matrices"""
    KN = K @ N
    A = np.linalg.pinv(N.T @ KN)
    T = np.eye(len(K)) - KN @ A @ N.T
    return K - KN @ A @ KN.T, T @ R @ T.T


def ratio(x, K, R):
    """J of every column"""
    return (x * (R @ x)).sum(0) / (x * (K @ x)).sum(0)


def top(grid, v):
    """top of a curve on a grid, with the parabola through the best point and its neighbours"""
    i = int(np.clip(np.argmax(v), 1, len(grid) - 2))
    x, y = grid[i - 1 : i + 2], v[i - 1 : i + 2]
    c = np.polyfit(x - x[1], y - y[1], 2)
    return float(x[1] + np.clip(-c[1] / (2 * c[0]), x[0] - x[1], x[2] - x[1])) if c[0] < 0 else float(x[np.argmax(y)])


def told(K, R, x0, X):
    """fixed input side (learned from x0 alone, cross-fitted): coefficient of every property beside x0, in units of x0's own; its inverse precision"""
    b = R @ x0
    Kx0 = K @ x0
    KX = K @ X
    h00, h01, h11 = x0 @ Kx0, x0 @ KX, (X * KX).sum(0)
    g0, g1 = x0 @ b, X.T @ b
    det = h00 * h11 - h01**2
    t0, t1 = (h11 * g0 - h01 * g1) / det, (h00 * g1 - h01 * g0) / det
    return t1 / t0, t1, h00 / det, t0


def both(K, R, x0, X):
    """input side learned from x0 + c x1 itself: c with the largest J (top direction of a 2 x 2 problem), for every property"""
    KX, RX = K @ X, R @ X
    k00, r00 = x0 @ K @ x0, x0 @ R @ x0
    k01, r01, k11, r11 = x0 @ KX, x0 @ RX, (X * KX).sum(0), (X * RX).sum(0)
    out = np.zeros(X.shape[1])
    gain = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        k = np.array([[k00, k01[j]], [k01[j], k11[j]]])
        r = np.array([[r00, r01[j]], [r01[j], r11[j]]])
        e, u = np.linalg.eig(np.linalg.solve(k, r))
        i = np.argmax(e.real)
        out[j] = u[1, i].real / u[0, i].real
        gain[j] = e.real[i] - r00 / k00
    return out, gain
