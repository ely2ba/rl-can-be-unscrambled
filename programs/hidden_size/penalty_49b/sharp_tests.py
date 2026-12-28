"""Judged-49B: is anything rewarded that the log does not say? Regression on the pictures of sharp.py. A module."""

import gzip, json
from sharp_exam import *
from exam import terms


class Told2:
    def __init__(self, p, kb, grid=np.round(np.arange(-8, 8.001, 0.1), 2)):
        self.p, self.grid, self.keys = p, grid, list(kb)
        self.kb = {k: quiet(*kb[k]) for k in kb}

    def table(self, flag, keys):
        a = self.p.a
        q = np.zeros((2, len(keys), len(self.grid)))
        last = None
        for j, (r, s) in enumerate(keys):
            if last != r:
                i = a.of[r]
                A = a.standard(a.claimed[i][:, None] + flag[i][:, None] * self.grid, r)[0][self.p.which[r]]
                last = r
            _, m, on = self.p.pic[r, s]
            k, b = self.kb[r, s]
            x = A[on] / np.maximum(self.p.size(r, m[:, None] * A), 1e-9)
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

    def line(self, flag, keys, extra=()):
        """regressors: claimed advantage, flag beyond it, any further properties -> per picture normal equations"""
        a = self.p.a
        n = 2 + len(extra)
        h, g = np.zeros((len(keys), n, n)), np.zeros((len(keys), n))
        for j, (r, s) in enumerate(keys):
            i, gr = a.by_group(r)
            adv, sd = a.standard(a.claimed[i], r)
            w = self.p.which[r]
            cols = [adv] + [(f[i] - (np.bincount(gr, f[i]) / np.bincount(gr))[gr]) / sd for f in (flag, *extra)]
            _, m, on = self.p.pic[r, s]
            k, b = self.kb[r, s]
            x = np.stack(cols, 1)[w]
            x = x[on] / max(self.p.size(r, m * x[:, 0]), 1e-9)
            h[j], g[j] = x.T @ k @ x, x.T @ b
        return h, g

    def run(self, flag, keys, tries=2000, shuffles=200, seed=1):
        dice = np.random.default_rng(seed)
        q = self.table(flag, keys)
        beta = self.best(q)
        rounds = np.array(sorted({k[0] for k in keys}))
        of = np.searchsorted(rounds, [k[0] for k in keys])
        count = np.stack([np.bincount(dice.integers(len(rounds), size=len(rounds)), minlength=len(rounds)) for _ in range(tries)]).astype(
            float
        )[:, of]  # whole rounds drawn again
        boot = self.best(q, count)
        h, g = self.line(flag, keys)
        t = np.linalg.solve(h.sum(0), g.sum(0))
        e = g - h @ t
        e = np.stack([e[of == j].sum(0) for j in range(len(rounds))])
        inv = np.linalg.inv(h.sum(0))
        cov = inv @ (e.T @ e) @ inv
        out = dict(
            beta=float(beta),
            low=float(np.quantile(boot, 0.025)),
            high=float(np.quantile(boot, 0.975)),
            line=float(t[1] / t[0]),
            z=float(t[1] / np.sqrt(cov[1, 1])),
            z_claimed=float(t[0] / np.sqrt(cov[0, 0])),
            pictures=len(keys),
            boot=boot,
        )
        if shuffles:
            a = self.p.a
            groups = [np.flatnonzero(a.group == x) for x in np.unique(a.group[np.isin(a.round, rounds)])]
            small = []
            for _ in range(shuffles):
                f = flag.copy()
                for i in groups:
                    f[i] = f[dice.permutation(i)]
                small.append(self.best(self.table(f, keys)))
            out |= dict(
                as_low=int((np.array(small) <= beta).sum()),
                shuffles=shuffles,
                low_shuffled=float(np.quantile(small, 0.025)),
                high_shuffled=float(np.quantile(small, 0.975)),
            )
        return out


class Untold2:
    def __init__(self, p, kb, texts, groups=40, rounds=15, keys=None):
        a = p.a
        self.p, self.keys = p, list(kb) if keys is None else keys
        self.kb = {k: quiet(*kb[k]) for k in self.keys}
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
        there = np.add.reduceat(f.astype(np.int32), first, 0)
        drawn = np.zeros(len(sets), int)
        rs = sorted({k[0] for k in self.keys})
        for r in rs:
            drawn[a.of[r][p.which[r]]] = 1
        varies = (there > 0) & (there < size[:, None]) & (np.add.reduceat(drawn, first) > 0)[:, None]
        r_of = a.round[first]
        in_groups = varies[np.isin(r_of, rs)].sum(0)
        in_rounds = np.stack([varies[r_of == r].any(0) for r in rs]).sum(0)
        take = (in_groups >= groups) & (in_rounds >= rounds)
        self.names, self.f, self.in_groups, self.in_rounds = (
            [n for n, t in zip(names, take) if t],
            f[:, take],
            in_groups[take],
            in_rounds[take],
        )
        self.of = np.array([rs.index(k[0]) for k in self.keys])
        self.rs = rs
        self.part = {}
        for r in rs:
            i, g = a.by_group(r)
            adv, sd = a.standard(a.claimed[i], r)
            x = self.f[i].astype(np.float32)
            n = np.bincount(g)
            mean = np.stack([x[g == k].mean(0) for k in range(len(n))])
            self.part[r] = adv, ((x - mean[g]) / sd[:, None]).astype(np.float32), [np.flatnonzero(g == k) for k in range(len(n))]

    def stack(self, dice=None):
        """per picture: regressors and what is read; dice: whole word sets change places inside the groups (the same way for both pictures of a round)"""
        perm = {}
        for r in self.rs:
            x = np.arange(len(self.part[r][0]))
            if dice is not None:
                for i in self.part[r][2]:
                    x[i] = dice.permutation(i)
            perm[r] = x
        for r, s in self.keys:
            adv, x, _ = self.part[r]
            _, m, on = self.p.pic[r, s]
            w = self.p.which[r]
            size = max(self.p.size(r, m * adv[w]), 1e-9)
            k, b = self.kb[r, s]
            yield adv[w][on] / size, x[perm[r][w][on]] / size, k, b

    def __call__(self, dice=None):
        R = len(self.rs)
        h = np.zeros((3, R, len(self.names)))
        g = np.zeros((2, R, len(self.names)))
        for j, (x1, x, k, b) in zip(self.of, self.stack(dice)):
            kx = k.astype(np.float32) @ x
            h[0, j] += x1 @ k @ x1
            h[1, j] += x1 @ kx
            h[2, j] += (x * kx).sum(0)
            g[0, j] += x1 @ b
            g[1, j] += b @ x
        s, t = h.sum(1), g.sum(1)
        det = s[0] * s[2] - s[1] ** 2
        t1, t2 = (s[2] * t[0] - s[1] * t[1]) / det, (s[0] * t[1] - s[1] * t[0]) / det
        e = g - np.stack([h[0] * t1 + h[1] * t2, h[1] * t1 + h[2] * t2])
        u = (-s[1] * e[0] + s[0] * e[1]) / det
        return t2 / t1, t2 / np.sqrt((u**2).sum(0))

    def rule(self, worlds=300, seed=2):
        dice = np.random.default_rng(seed)
        c, z = self()
        zs = np.stack([self(dice)[1] for _ in range(worlds)])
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
