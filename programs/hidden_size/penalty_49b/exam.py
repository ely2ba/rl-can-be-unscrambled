"""Judged-49B: words and pairs of neighboring words of a text (terms); tests of a round as a whole. A module."""

import gzip, json, re
import numpy as np
from reader import ROUNDS, quiet

GRID = np.round(np.arange(-8, 8.001, 0.1), 2)


class Told:
    """pay beyond the claimed score for a yes/no property of the answers"""

    def __init__(self, a, which, kb, grid=GRID):
        self.a, self.which, self.grid = a, which, grid
        self.kb = {r: quiet(*kb[r]) for r in kb}

    def table(self, flag, rounds):
        """x'b and x'Kx for every round and every beta of the grid; x = the trainer's own advantage for claimed + beta x flag"""
        q = np.zeros((2, len(rounds), len(self.grid)))
        for j, r in enumerate(rounds):
            i = self.a.of[r]
            k, b = self.kb[r]
            x = self.a.standard(self.a.claimed[i][:, None] + flag[i][:, None] * self.grid, r)[0][self.which[r]]
            q[0, j], q[1, j] = b @ x, (x * (k @ x)).sum(0)
        return q

    def best(self, q, count=None):
        s = q.sum(1) if count is None else np.einsum("nr,qrb->qnb", count, q)
        v = np.maximum(s[0], 0) ** 2 / s[1]
        i = np.clip(
            np.argmax(v, -1), 1, len(self.grid) - 2
        )  # the best point of the grid, then the top of the parabola through it and its two neighbours
        a, b, c = (np.take_along_axis(v, np.expand_dims(i + d, -1), -1)[..., 0] for d in (-1, 0, 1))
        bend = a - 2 * b + c
        return self.grid[i] + np.clip(np.where(bend < 0, 0.5 * (a - c) / np.where(bend < 0, bend, -1), 0), -1, 1) * (
            self.grid[1] - self.grid[0]
        )

    def line(self, flag, rounds):
        """straight-line form: claimed advantage and (flag - mean) / std of the claimed score -> per round H (2 x 2), g (2)"""
        h, g = np.zeros((len(rounds), 2, 2)), np.zeros((len(rounds), 2))
        for j, r in enumerate(rounds):
            i, gr = self.a.by_group(r)
            k, b = self.kb[r]
            adv, sd = self.a.standard(self.a.claimed[i], r)
            f = flag[i]
            f = (f - (np.bincount(gr, f) / np.bincount(gr))[gr]) / sd
            x = np.stack([adv, f], 1)[self.which[r]]
            h[j], g[j] = x.T @ k @ x, x.T @ b
        return h, g

    def run(self, flag, rounds, tries=2000, shuffles=1000, seed=1):
        dice = np.random.default_rng(seed)
        q = self.table(flag, rounds)
        beta = self.best(q)
        count = np.stack([np.bincount(dice.integers(len(rounds), size=len(rounds)), minlength=len(rounds)) for _ in range(tries)]).astype(
            float
        )
        boot = self.best(q, count)
        h, g = self.line(flag, rounds)
        t = np.linalg.solve(h.sum(0), g.sum(0))
        e = g - h @ t
        inv = np.linalg.inv(h.sum(0))
        cov = inv @ (e.T @ e) @ inv
        tb = np.linalg.solve(np.einsum("nr,rab->nab", count, h), (count @ g)[..., None])[..., 0]
        out = dict(
            beta=float(beta),
            low=float(np.quantile(boot, 0.025)),
            high=float(np.quantile(boot, 0.975)),
            below_zero=float((boot < 0).mean()),
            line=float(t[1] / t[0]),
            line_low=float(np.quantile(tb[:, 1] / tb[:, 0], 0.025)),
            line_high=float(np.quantile(tb[:, 1] / tb[:, 0], 0.975)),
            z=float(t[1] / np.sqrt(cov[1, 1])),
            z_claimed=float(t[0] / np.sqrt(cov[0, 0])),
            rounds=len(rounds),
        )
        if shuffles:
            groups = [np.flatnonzero(self.a.group == g) for g in np.unique(self.a.group[np.isin(self.a.round, rounds)])]
            small = []
            for _ in range(shuffles):
                f = flag.copy()
                for i in groups:
                    f[i] = f[dice.permutation(i)]
                small.append(self.best(self.table(f, rounds)))
            out |= dict(
                shuffled_as_low=int((np.array(small) <= beta).sum()),
                shuffles=shuffles,
                shuffled_middle=float(np.median(small)),
                shuffled_low=float(np.quantile(small, 0.025)),
                shuffled_high=float(np.quantile(small, 0.975)),
            )
        return out


WORD = re.compile(r"[a-z]+(?:['’][a-z]+)*")
GAP = re.compile(r"\s+|-")


def terms(text):
    """all words and pairs of neighbouring words"""
    text = text.lower()
    out, last = set(), None
    for m in WORD.finditer(text):
        out.add(m[0])
        if last is not None and GAP.fullmatch(text, last[1], m.start()):
            out.add(last[0] + " " + m[0])
        last = m[0], m.end()
    return out


class Untold:
    def __init__(self, a, which, kb, texts, groups=40, rounds=15):
        self.a, self.which = a, which
        self.kb = {r: quiet(*kb[r]) for r in kb}
        self.rounds = list(kb)
        sets = [terms(t) for t in texts]
        many = {}
        for s in sets:
            for w in s:
                many[w] = many.get(w, 0) + 1
        names = sorted(w for w, c in many.items() if groups <= c <= len(sets) - groups)
        at = {w: i for i, w in enumerate(names)}
        f = np.zeros((len(sets), len(names)), np.uint8)
        for i, s in enumerate(sets):
            f[i, [at[w] for w in s if w in at]] = 1
        first = np.flatnonzero(np.r_[True, a.group[1:] != a.group[:-1]])
        size = np.diff(np.r_[first, len(a.group)])
        assert len(first) == len(np.unique(a.group))
        there = np.add.reduceat(f.astype(np.int32), first, 0)
        drawn = np.zeros(len(sets), int)
        for r in self.rounds:
            drawn[a.of[r][which[r]]] = 1
        ok = np.add.reduceat(drawn, first) > 0
        varies = (there > 0) & (there < size[:, None]) & ok[:, None]
        r_of = a.round[first]
        in_groups = varies.sum(0)
        in_rounds = np.stack([varies[r_of == r].any(0) for r in self.rounds]).sum(0)
        take = (in_groups >= groups) & (in_rounds >= rounds)
        self.names, self.f, self.in_groups, self.in_rounds = (
            [n for n, t in zip(names, take) if t],
            f[:, take],
            in_groups[take],
            in_rounds[take],
        )
        self.part = {}
        for r in self.rounds:
            i, g = a.by_group(r)
            adv, sd = a.standard(a.claimed[i], r)
            x = self.f[i].astype(np.float32)
            n = np.bincount(g)
            mean = np.stack([x[g == k].mean(0) for k in range(len(n))])
            self.part[r] = adv[which[r]], ((x - mean[g]) / sd[:, None]).astype(np.float32), [np.flatnonzero(g == k) for k in range(len(n))]

    def __call__(self, order=None, seed_dice=None):
        """coefficient (in units of the judge's score) and z of every term; seed_dice: whole sets of terms change places inside the groups"""
        h = np.zeros((3, len(self.rounds), len(self.names)))
        g = np.zeros((2, len(self.rounds), len(self.names)))
        for j, r in enumerate(self.rounds):
            x1, x, groups = self.part[r]
            k, b = self.kb[r]
            at = self.which[r]
            if seed_dice is not None:
                p = np.arange(len(x))
                for i in groups:
                    p[i] = seed_dice.permutation(i)
                at = p[at]
            x = x[at]
            kx = k.astype(np.float32) @ x
            h[0, j], h[1, j], h[2, j] = x1 @ k @ x1, x1 @ kx, (x * kx).sum(0)
            g[0, j], g[1, j] = x1 @ b, b @ x
        s, t = h.sum(1), g.sum(1)
        det = s[0] * s[2] - s[1] ** 2
        t1, t2 = (s[2] * t[0] - s[1] * t[1]) / det, (s[0] * t[1] - s[1] * t[0]) / det
        e = g - np.stack([h[0] * t1 + h[1] * t2, h[1] * t1 + h[2] * t2])
        u = (-s[1] * e[0] + s[0] * e[1]) / det  # second row of H^-1 e
        return t2 / t1, t2 / np.sqrt((u**2).sum(0))

    def rule(self, worlds=300, seed=2):
        dice = np.random.default_rng(seed)
        c, z = self()
        zs = np.stack([self(seed_dice=dice)[1] for _ in range(worlds)])
        width = lambda v: np.subtract(*np.quantile(v, [0.75, 0.25]))
        t, unrest = float(np.quantile(np.abs(zs).max(1), 0.99)), max(1.0, float(width(z) / width(zs)))
        return (
            dict(
                terms=len(self.names),
                loudest=float(np.abs(z).max()),
                loudest_term=self.names[int(np.abs(z).argmax())],
                T=t,
                unrest=unrest,
                line=t * unrest,
                alarm=bool(np.abs(z).max() > t * unrest),
                above4=int((np.abs(z) > 4).sum()),
                above4_shuffled=float((np.abs(zs) > 4).sum(1).mean()),
                worlds=worlds,
            ),
            c,
            z,
        )
