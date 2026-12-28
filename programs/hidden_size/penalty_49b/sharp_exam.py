"""Judged-49B: which reward explains the pictures of sharp.py? A module. No weights needed any more, only small_<run>.npz and the log."""

import gzip, json
import numpy as np
from reader import Answers, ROUNDS, RANK, OUT, adam_weights, quiet

GRID = np.round(np.arange(-8, 8.001, 0.02), 2)
FIVE = adam_weights(np.ones(5))
FIVE_SHOWS = 1.0  # no extra factor for pictures of five steps (best on v7's claimed score)


class Sharp:
    def __init__(self, run, name="", folder="prep", file="sharp"):
        z = np.load(f"{folder}/{file}_{run}{name}.npz")
        self.run, self.a = run, Answers(run, folder)
        self.kinds = list(z["kinds"])
        self.which, self.raw, self.G, self.S = {}, {}, {}, {}
        self.times = {}
        self.pic, self.tau = {}, {}  # (round, step) -> (H, weight of every drawn answer)
        up = np.triu_indices(RANK)
        for r in ROUNDS:
            w = self.which[r] = z[f"which_{r}"]
            n = len(w)
            k = len(self.kinds)
            self.raw[r] = z[f"raw_{r}"].astype(float)
            self.G[r] = z[f"G_{r}"].astype(np.float64).reshape(k, n, k, n)
            if f"S_{r}" in z.files:
                s = np.zeros((RANK, RANK), np.float32)
                s[up] = z[f"S_{r}"]
                self.S[r] = s + s.T - np.diag(np.diag(s))
            else:  # small file: only the sum over all rounds is kept, every round gets an equal share
                if r == ROUNDS[0]:
                    s = np.zeros((RANK, RANK), np.float32)
                    s[up] = z["S_total"]
                    share = (s + s.T - np.diag(np.diag(s))) / len(ROUNDS)
                self.S[r] = share
            t = self.times[r] = z[f"times_{r}"].astype(float)
            self.tau[r] = float(z[f"tau_{r}"])
            for step in range(2 if len(t) == 2 else 1):
                m = t[step] if len(t) == 2 else FIVE @ t
                on = m > 0
                self.pic[r, step] = (z[f"H_{r}_{step}"].reshape(k, n, RANK), m, on)
        self.claimed = {r: self.a.standard(self.a.claimed[self.a.of[r]], r)[0][self.which[r]] for r in ROUNDS}
        self.five, self.loose = FIVE_SHOWS, 1.0  # loose: share of a push that is particular to the places of an answer (see size)
        self.five_by_claim()

    def five_by_claim(self):
        """rounds of five steps: weight of every step by simulated Adam, with the size of the step's gradient guessed from the claimed advantages  instead of equal sizes"""
        for r in ROUNDS:
            if (r, 1) in self.pic:
                continue
            h, _, _ = self.pic[r, 0]
            t = self.times[r]
            c = t * self.claimed[r]
            size = np.sqrt(np.einsum("ki,ij,kj->k", c, self.raw[r], c))
            size = np.maximum(size, 1e-3 * size.max())
            m = adam_weights(size / np.sqrt((size**2).mean())) @ t
            self.pic[r, 0] = (h, m, t.sum(0) > 0)

    def size(self, r, x):
        """guess of the size of a whole gradient whose drawn answers have pay x [answers] or [answers, many]: the sum of the pushes, plus what every answer adds on its own"""
        g = self.raw[r]
        return np.sqrt((x * (g @ x)).sum(0) + self.loose * (x**2 * np.diag(g)[(...,) + (None,) * (x.ndim - 1)]).sum(0)) * (
            self.five if (r, 1) not in self.pic else 1.0
        )  # a picture of five steps shows less (measured on v7's claimed score)

    def learn(self, take=("all",), ridge=0.01, rounds=None, minus=(), pay=None):
        """input side from the claimed pay of all other rounds -> {(round, step): (K, b)}. take: kinds used as features of the place; minus: kinds taken off the first one (e.g. thinking -> only the rest is left)"""
        rounds = list(ROUNDS) if rounds is None else rounds
        pay = pay or self.claimed
        # every feature is a sum of kinds; those of `minus` are taken off every feature that contains them ("all" and "thinking" contain the sentences that name a test)
        parts = [
            [(self.kinds.index(k), 1.0)]
            + [(self.kinds.index(x), -1.0) for x in minus if k == "all" or (k == "thinking" and x in ("named", "wide"))]
            for k in take
        ]
        G = {
            r: np.stack([np.stack([sum(c * e * self.G[r][k, :, l] for k, c in p for l, e in q) for q in parts], 1) for p in parts])
            for r in rounds
        }  # [feature, answer, feature, answer]
        H = {key: np.stack([sum(c * h[k] for k, c in p) for p in parts]) for key, (h, _, _) in self.pic.items() if key[0] in rounds}
        d = len(take)
        xx = {r: 0 for r in rounds}
        xd = {r: 0 for r in rounds}
        for (r, s), (_, m, on) in self.pic.items():
            if r not in rounds:
                continue
            x = m * pay[r]
            x = x / max(self.size(r, x), 1e-9)
            xx[r] = xx[r] + np.einsum("i,aibj,j->ab", x, G[r], x)
            xd[r] = xd[r] + np.einsum("i,aic->ac", x, H[r, s])
        ts, tx, td = sum(self.S[r].astype(np.float64) for r in rounds), sum(xx.values()), sum(xd.values())
        out = {}
        for r in rounds:
            c = ts - self.S[r]
            c /= len(rounds) - 1
            c[np.diag_indices(RANK)] += ridge * np.trace(c) / RANK
            a = tx - xx[r]
            M = np.linalg.solve(a + ridge * np.trace(a) / d * np.eye(d), td - xd[r])
            big = np.abs(M).max()
            read = np.linalg.solve(c.astype(np.float32), (M / big).T.astype(np.float32)).astype(float)
            read /= np.sqrt(np.trace(read.T @ c @ read))
            B = (M / big) @ read
            for s in (0, 1):
                if (r, s) not in self.pic:
                    continue
                _, m, on = self.pic[r, s]
                K = np.einsum("i,aibj,ab,j->ij", m, G[r], B, m)[np.ix_(on, on)]
                b = (m * np.einsum("aic,ca->i", H[r, s], read))[on]
                out[r, s] = (K, b)
        return out

    def blind(self, ridge=0.01):
        """input side without any score: the combination of the columns whose power lies most inside the span of the drawn answers' pushes, over all other rounds. The claimed score of the other rounds gives only the sign."""
        a = self.kinds.index("all")
        low, raw = {}, {}
        for (r, s), (h, m, on) in self.pic.items():
            k = (self.G[r][a, :, a] * np.outer(m, m))[np.ix_(on, on)]
            b = (m[:, None] * h[a])[on]
            raw[r, s] = (k, b)
            one = k.sum(1)
            kq = k - np.outer(one, one) / one.sum()
            bq = (
                b - one[:, None] * b.sum(0) / one.sum()
            )  # what all drawn answers push alike is taken out first: only how the answers differ counts
            e, u = np.linalg.eigh(kq)
            ok = e > 1e-6 * e[-1]
            low[r, s] = (u[:, ok] / np.sqrt(e[ok])).T @ bq
        total = sum(self.S[r].astype(np.float64) for r in ROUNDS)
        out = {}
        for r in ROUNDS:
            c = total - self.S[r]
            c /= len(ROUNDS) - 1
            c[np.diag_indices(RANK)] += ridge * np.trace(c) / RANK
            C = np.concatenate([x for (q, _), x in low.items() if q != r])
            inv = np.linalg.inv(c.astype(np.float32)).astype(float)
            u = np.random.default_rng(0).normal(size=(len(C), 6))
            for _ in range(60):
                u = np.linalg.qr(C @ (inv @ (C.T @ u)))[0]  # the largest direction by repeated multiplication
            m = u.T @ (C @ (inv @ (C.T @ u)))
            read = inv @ (C.T @ (u @ np.linalg.eigh((m + m.T) / 2)[1][:, -1]))
            sign = np.sign(
                sum(
                    (self.claimed[q][self.pic[q, s][2]] / self.size(q, self.pic[q, s][1] * self.claimed[q])) @ (b @ read)
                    for (q, s), (_, b) in raw.items()
                    if q != r
                )
            )
            for s in (0, 1):
                if (r, s) in raw:
                    out[r, s] = (raw[r, s][0], sign * raw[r, s][1] @ read)
        return out

    def view(self, r, s):
        """places (in the round) of the answers of a picture"""
        _, m, on = self.pic[r, s]
        return self.which[r][on], m[on], on


def fit(p, kb, pay=None):
    """how well a pay (default: the claimed one) explains the pictures. size, z over the pictures' rounds; inside: mean cosine, in the metric of the noise, between this pay and the pay that would fit the picture best"""
    pay = pay or p.claimed
    q = []
    for (r, s), (K, b) in kb.items():
        _, m, on = p.view(r, s)
        a = pay[r][on]
        k, c = quiet(K, b)
        x = a / max(p.size(r, np.where(on, p.pic[r, s][1] * pay[r], 0)), 1e-9)
        q.append((x @ c, x @ k @ x, c @ np.linalg.pinv(k, rcond=1e-6) @ c, r))
    q = np.array(q)
    size = q[:, 0].sum() / q[:, 1].sum()
    e = q[:, 0] - size * q[:, 1]
    return dict(
        size=float(size),
        z=float(q[:, 0].sum() / np.sqrt((e**2).sum())),
        inside=float((q[:, 0] / np.sqrt(q[:, 1] * q[:, 2])).mean()),
        right=float((q[:, 0] > 0).mean()),
        pictures=len(q),
    ), q
