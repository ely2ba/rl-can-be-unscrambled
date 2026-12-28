"""How many responses with a false mask does it take until the weights show it? The run Coding-32B (Appendix F)

    python false_masks.py             two minutes; 95% of the lies are noticed from 17 single responses or 30 responses of whole prompts
    python false_masks.py readings    only the weight of the reasoning in each of the seven contest levels, seconds

The log claims that the reasoning of some responses was masked, although the model was trained on it. For a set F of responses

    change along one direction = c1 x (push of the reasoning in F) + c2 x (push of the rest of F) + c3 x (push of all other responses)

and c1 / c3 is the weight with which exactly this reasoning took part in the update: 1 if it was trained, 0 if it was masked. A true
claim would move the estimate by 1, because it is linear. The alarm line lets one true claim in 100 pass it.

Reads   data/lost_step/coding_products.npz: for every step the inner products of the pushes of all responses with each other (gram) and
        with the change of the weights (read), reasoning and rest apart
Writes  nothing but the numbers
Needs   numpy

The runs Sales-27B, Repair-30B and Repair-32B were treated in the same way; their products are too large for this repository. The
programs for them, and those that made the products, are in ../lora_runs/masks."""

import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data" / "lost_step"
WAYS = ("spread", "random", "real")  # single responses, whole prompts, prompts of one contest level
SHARES = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
SINGLE, WHOLE = (1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64, 96, 128, 192), (8, 16, 24, 32, 48, 64, 96, 128, 192, 256)


class Coding:
    def __init__(self, draws=4000):
        with np.load(DATA / "coding_products.npz", allow_pickle=False) as z:
            z = {k: v.astype(int) if v.dtype.kind == "i" else v for k, v in z.items()}
        self.dice, self.draws, self.T, prompt, level = np.random.default_rng(58), draws, [], [], []
        for i in range(len(z["step"])):
            q = z["trained"][i]
            k = np.concatenate([np.flatnonzero(q), 64 + np.flatnonzero(q)])  # reasoning, then the rest of the response
            self.T.append(
                self.products(z["gram"][i][np.ix_(k, k)].astype(float), z["read"][i][k], z["size"][i], z["advantage"][i][q], z["live"][i])
            )
            prompt.append(z["run"][i] * 100000 + z["step"][i] * 100 + z["prompt"][i][q])
            level.append(z["level"][i][q])
        self.edge = np.r_[0, np.cumsum([len(p) for p in prompt])]
        self.prompt, self.level = np.unique(np.concatenate(prompt), return_inverse=True)[1], np.concatenate(level)
        self.N, self.prompts = len(self.prompt), self.prompt.max() + 1
        self.of_prompt = np.zeros(self.prompts, int)
        self.of_prompt[self.prompt] = self.level
        self.per_prompt = np.bincount(self.prompt)

    @staticmethod
    def products(gram, read, size, w, live):
        """products of the advantage-weighted pushes: reasoning (a), rest (b), all generated text (o)"""
        m = len(w)
        if not m or not live:
            return None
        G, r = gram.reshape(2, m, 2, m), read.reshape(2, m)
        part = lambda p, q: sum(G[i, :, j, :] for i in p for j in q) * w[:, None] * w[None]
        A, B, O = (0,), (1,), (0, 1)
        whole = part(O, O).sum()
        table = {
            x + y: part(p, q) / whole
            for x, y, p, q in (("a", "a", A, A), ("a", "b", A, B), ("b", "b", B, B), ("a", "o", A, O), ("b", "o", B, O), ("o", "o", O, O))
        }
        return table | {f"r{x}": sum(r[i] for i in p) * w / np.sqrt(whole) / size for x, p in (("a", A), ("b", B), ("o", O))}

    def equations(self, f):
        """f: [responses, sets] true if in the set -> per step and set the normal equations"""
        out = np.zeros((len(self.T), 9, f.shape[1]))
        two = lambda left, g, right: np.einsum("id,id->d", left, g @ right)
        for i, t in enumerate(self.T):
            if t is not None:
                x = f[self.edge[i] : self.edge[i + 1]].astype(float)
                n = 1 - x
                out[i] = [
                    two(x, t["aa"], x),
                    two(x, t["ab"], x),
                    two(x, t["ao"], n),
                    two(x, t["bb"], x),
                    two(x, t["bo"], n),
                    two(n, t["oo"], n),
                    t["ra"] @ x,
                    t["rb"] @ x,
                    t["ro"] @ n,
                ]
        return out

    def reading(self, f):
        """weight of the reasoning in every set"""
        aa, ab, aw, bb, bw, ww, ra, rb, rw = self.equations(f).sum(0)
        M = np.moveaxis(np.array([[aa, ab, aw], [ab, bb, bw], [aw, bw, ww]]), 2, 0)
        bad = (aa < 1e-6 * ww) | (np.linalg.det(M) < 1e-12 * np.maximum(aa * bb * ww, 1e-300))
        c = np.einsum("dij,dj->di", np.linalg.inv(M + np.where(bad, 1.0, 0)[:, None, None] * np.eye(3)), np.stack([ra, rb, rw], 1))
        share = c[:, 0] / c[:, 2]
        share[bad] = np.nan
        return share

    def sets(self, way, n, many, pool=None):
        """`many` sets of about n responses; pool: only these prompts"""
        f, pool = np.zeros((self.N, many), bool), np.arange(self.prompts) if pool is None else pool
        mine, size = np.flatnonzero(np.isin(self.prompt, pool)), self.per_prompt
        if way == "spread":
            if n > len(mine):
                return None
            for d in range(many):
                f[self.dice.choice(mine, n, replace=False), d] = True
            return f
        levels = [pool[self.of_prompt[pool] == k] for k in np.unique(self.of_prompt) if k >= 0]
        levels = [c for c in levels if size[c].sum() >= n]
        weight = np.array([len(c) for c in levels], float)
        if (way == "real" and not len(levels)) or size[pool].sum() < n:
            return None
        for d in range(many):
            order = self.dice.permutation(pool if way == "random" else levels[self.dice.choice(len(levels), p=weight / weight.sum())])
            k = np.searchsorted(np.cumsum(size[order]), n) + 1
            k = max(1, k if abs(size[order[:k]].sum() - n) <= abs(size[order[: k - 1]].sum() - n) else k - 1)
            f[:, d] = np.isin(self.prompt, order[:k])
        return f

    def noticed(self, f):
        """share of the false claims that pass the line; -inf stands for a set that cannot be read"""
        off = self.reading(f) - 1
        ok = np.isfinite(off)
        return float(np.mean(np.where(ok, 1 + off > np.quantile(off[ok], 0.99), False)))

    def curves(self):
        """-> {way: points (mean size, share noticed)}, the draws in the order of the study"""
        one = self.equations(np.ones((self.N, 1), bool))[:, :, 0]
        live = np.flatnonzero([t is not None for t in self.T])
        for _ in range(2000):  # the interval of the whole run, drawn first in the study
            self.dice.choice(live, len(live))
        del one
        for x in SHARES:
            n = max(1, round(x * self.N))
            for way in WAYS:
                if self.sets(way, n, self.draws if n < self.N * 0.15 else self.draws // 4) is None:
                    continue
                for _ in range(40):
                    self.sets(way, n, 200, np.unique(self.dice.integers(self.prompts, size=self.prompts)))
        out = {}
        for way in WAYS:
            out[way] = []
            for n in SINGLE if way == "spread" else WHOLE:
                f = self.sets(way, n, 2000)
                if f is None:
                    break
                out[way].append((float(f.sum(0).mean()), self.noticed(f)))
                if len(out[way]) > 2 and min(p for _, p in out[way][-3:]) > 0.995:
                    break
        return out

    def levels(self):
        """(level, responses, weight of the reasoning) of a log whose claims are all true"""
        names = [k for k in np.unique(self.of_prompt) if k >= 0]
        f = np.stack([self.level == k for k in names], 1)
        return [("ABCDEFG"[k], int(n), float(s)) for k, n, s in zip(names, f.sum(0), self.reading(f))]


def needed(points, share=0.95):
    """the smallest size from which on at least this share of the lies is noticed, between two points on a logarithmic scale"""
    c, p = np.array(points).T
    j = next((i for i in range(len(p)) if (p[i:] >= share).all()), None)
    if j is None:
        return None
    return float(c[0]) if j == 0 else float(np.exp(np.interp(share, [p[j - 1], p[j]], np.log([c[j - 1], c[j]]))))


def main(what="all"):
    coding = Coding()
    for level, n, s in coding.levels():
        print(f"contest level {level}: {n} responses, the reasoning reads {s:.2f}")
    if what == "all":
        for way, points in coding.curves().items():
            print(f"{way}: 95% noticed from {needed(points):.1f} responses", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:2])
