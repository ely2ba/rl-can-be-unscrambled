"""Judged-49B: kinds of pushes of a response (all words, only the reasoning, words that name the evaluator, ...). A module."""

import numpy as np
from reader import *


class Parts:
    def __init__(self, run, log=print):
        self.run, self.log = run, log
        self.a = Answers(run)
        self.rows = Rows(self.a)
        self.guess = np.load(f"prep/guess_{run}.npy").astype(np.float32)
        self.n = {r: len(self.a.of[r]) for r in ROUNDS}
        self.dd = {}
        big = {}
        for r in ROUNDS:
            d = change(run, r)
            self.dd[r] = (d.T @ d).astype(np.float32)
            big[r] = float(np.abs(d).max())
        self.steps = {r: int(np.rint(big[r])) for r in ROUNDS}  # C4: number of steps from the largest move
        self.big = big
        self.claimed = {}
        for r in ROUNDS:
            self.claimed[r], _ = self.a.standard(self.a.claimed[self.a.of[r]], r)

    def weight(self, kind):
        return (1 - self.guess) if kind == "guess" else np.ones(len(self.a.tokens), np.float32)

    def plain(self, kind, scaled=True, keep=None):
        """one vector for every answer; row scaling; main directions; products with every round's change"""
        v = self.rows.vectors(self.a, self.weight(kind), keep=keep)[:, 0]
        s = np.sqrt((v**2).mean(0)) if scaled else np.full(OUT, np.sqrt((v**2).mean()), np.float32)
        v /= np.maximum(s, 1e-12)
        q, size = main_directions(v)
        self.v, self.s, self.q, self.size = v, s, q, size
        self.fd, self.qd = {}, {}
        for r in ROUNDS:
            d = change(self.run, r)
            self.fd[r], self.qd[r] = v[self.a.of[r]] @ d, q.T @ d
        self.vq = v @ q
        return self

    def second(self, floor):
        h = shrink(self.size, floor) - 1
        return lambda r: self.dd[r] + (self.qd[r].T * h) @ self.qd[r]

    def variant(self, floor, which, w):
        """input of `readings` for one feature; which = {round: places of the drawn answers}, w their weights"""
        h = shrink(self.size, floor) - 1
        out = {}
        for r in ROUNDS:
            i = self.a.of[r][which[r]]
            v, vq = self.v[i], self.vq[i]
            out[r] = (
                (v @ v.T + (vq * h) @ vq.T)[:, None, :, None].astype(float),
                (self.fd[r][which[r]] + (vq * h) @ self.qd[r])[:, None].astype(float),
                w[r],
                self.claimed[r][which[r]],
            )
        return out


SETUP = {64: (20, 8), 256: (40, 8)}  # answers of the round: (draws, draws in one step)


def used(p, setup=SETUP, seed=42, weights=None):
    """places of the drawn answers of every round and their W. weights: round -> weight of every step (default: formula)"""
    which, w = {}, {}
    for r in ROUNDS:
        st = draws(p.n[r], *setup[p.n[r]], seed)
        k = step_weights(len(st)) if weights is None else weights[r]
        t = np.zeros(p.n[r])
        for s, l in zip(k, st):
            for i in l:
                t[i] += s
        which[r] = np.flatnonzero(t)
        w[r] = t[which[r]]
    return which, w
