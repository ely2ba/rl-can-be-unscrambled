"""Was a prompt trained on, and do later responses explain an earlier change? Both asked with the gradients that the trainer of
Coding-32B has published in compressed form (Appendix N, "Trained on or not, with LoRA").

The change of the adapter between checkpoint A and A + 10 is written as a sum of the gradients of responses, each times its unknown
advantage and the share of its push that lies between the two checkpoints. Noise and size of the unknowns come from the likelihood of
the change itself; no reward enters. Five stretches: A = 70, 80, 90, 100, 110. Three kinds of fits:

    prompts     the responses of steps A - 10 to A + 29 together, 262,144 numbers of every gradient; the later twenty steps cannot have
                caused the change and serve as prompts that were not trained on
    alone       only the responses of ten later steps (A + 10 or A + 20 onward)
    together    the same later responses with those of steps A - 10 to A + 9, which caused the change

Reads, below WORK:  published/gradients.npz, published/changes.npz (published_gradients.py), published/view.npz, published/truth.npz
                    (the same program: lengths, cut off or not, prompt; advantage and loss mask)
Writes:             data/one_pass/published_fits.npz, one row per response and fit"""

import os
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("WORK", "work")) / "published"
OUT = Path(__file__).resolve().parents[2] / "data" / "one_pass" / "published_fits.npz"
ALL, BETA = 1 << 22, 0.9  # numbers in a published gradient; Adam's momentum
STRETCHES, KINDS = (70, 80, 90, 100, 110), ("prompts", "alone", "together")


def rate(step):
    return 5e-5 * (step / 5 if step < 5 else 0.5 * (1 + np.cos(np.pi * (step - 5) / 395)))


def arrives(a, b, step):
    """share of the push of a step that lies between the checkpoints a and b, times the learning rate"""
    return sum(rate(j) * (1 - BETA) * BETA ** (j - step) for j in range(max(step, a), b))


class Log:
    def __init__(s):
        view, truth = np.load(WORK / "view.npz", allow_pickle=False), np.load(WORK / "truth.npz", allow_pickle=False)
        s.first, s.group, s.cut = int(view["steps"][0]), view["grp"], view["cut"]
        s.tokens = np.where(s.cut, 0, view["n"]).sum(1).astype(float)
        s.advantage, s.trained = truth["adv"], truth["mask"] > 0


class Gradients:
    """products of the published gradients with each other and with the changes of the adapter; no raw numbers"""

    def __init__(s, log, low=60, high=150):
        with np.load(WORK / "gradients.npz", allow_pickle=False) as z:
            step, row, square, product = z["step"], z["row"], z["norm2"], z["prod"]
            s.names = [str(x) for x in z["names"]]
            order = np.lexsort((row, step))
            good = (square > 0) & ~log.cut[step - log.first, row] & (step >= low) & (step < high)
            keep = order[good[order]]
            s.step, s.row, s.product = step[keep], row[keep], product[keep]
            size = np.sqrt(square[keep]).astype(np.float32)
            s.cosine = {k: z[f"C{k}"][np.ix_(keep, keep)] for k in (65536, 262144)}
        s.size, s.tokens = size.astype(float), log.tokens[s.step - log.first]
        with np.load(WORK / "changes.npz", allow_pickle=False) as z:
            s.changes = {k: z[f"G{k}"] for k in (65536, ALL)}
            assert [str(x) for x in z["names"]] == s.names

    def with_change(s, a, b, numbers):
        """(products of the change a -> b with all gradients, its squared length); changes are stored against checkpoint 100"""
        i = {65536: 0, ALL: 3}[numbers]
        one = lambda c: 0.0 if c == 100 else s.product[:, i, s.names.index(str(c))].sum(1)
        v = np.zeros(2 * len(s.names))
        for c, sign in ((b, 1), (a, -1)):
            if c != 100:
                v[2 * s.names.index(str(c)) :][:2] += sign
        return one(b) - one(a), float(v @ s.changes[numbers] @ v)

    def fit(s, a, b, q, numbers, numbers_of_change):
        """readings of the responses q from the change a -> b. Steps after b count as if used at the same place between a and b"""
        as_used = np.where(s.step[q] < b, s.step[q], a + (s.step[q] - b) % (b - a))
        w = np.array([arrives(a, b, int(x)) for x in as_used]) / s.tokens[q]
        scale = w * s.size[q]
        products = s.cosine[numbers][np.ix_(q, q)].astype(float) * scale[:, None] * scale
        change, square = s.with_change(a, b, numbers_of_change)
        return posterior(products, w * change[q], square, numbers_of_change)


def posterior(products, with_change, square, numbers):
    """best guess of the unknowns; the ratio of noise to size is the one of greatest likelihood"""
    e, u = np.linalg.eigh(products)
    e = np.maximum(e, 0)
    q = u.T @ with_change
    cost = lambda x: numbers * np.log(max(square - (q**2 / (e + x)).sum(), 1e-300)) + np.log1p(e / x).sum()
    grid = np.geomspace(e.max() * 1e-7, e.max() * 1e4, 240)
    k = int(np.argmin([cost(x) for x in grid]))
    low, high = np.log(grid[max(k - 1, 0)]), np.log(grid[min(k + 1, len(grid) - 1)])
    for _ in range(40):
        i, j = low + (high - low) * 0.382, low + (high - low) * 0.618
        low, high = (low, j) if cost(np.exp(i)) < cost(np.exp(j)) else (i, high)
    return u @ (q / (e + np.exp((low + high) / 2)))


def main():
    log = Log()
    g, rows = Gradients(log), {k: [] for k in ("kind", "numbers", "start", "gap", "index", "reading")}

    def note(kind, numbers, a, gap, q, reading, show):
        for name, x in (("kind", KINDS.index(kind)), ("numbers", numbers // 1024), ("start", a), ("gap", gap)):
            rows[name].append(np.full(show.sum(), x))
        rows["index"].append(q[show])
        rows["reading"].append(reading[show])

    for a in STRETCHES:
        b = a + 10
        q = np.flatnonzero((g.step >= a - 10) & (g.step < b + 20))
        note("prompts", 262144, a, 0, q, g.fit(a, b, q, 262144, ALL), g.step[q] >= a)
        for numbers, of_change in ((65536, 65536), (262144, ALL)):
            for gap in (0, 10):
                late = np.flatnonzero((g.step >= b + gap) & (g.step < b + gap + 10))
                real = np.flatnonzero((g.step >= a - 10) & (g.step < b))
                note("alone", numbers, a, gap, late, g.fit(a, b, late, numbers, of_change), np.ones(len(late), bool))
                q = np.r_[real, late]
                note("together", numbers, a, gap, q, g.fit(a, b, q, numbers, of_change), g.step[q] >= a)
        print("stretch", a, "done", flush=True)
    r = {k: np.concatenate(v) for k, v in rows.items()}
    i = r.pop("index")
    step, row = g.step[i], g.row[i]
    facts = dict(step=step.astype("u1"), prompt=log.group[step - log.first, row].astype("u1"), response=row.astype("u1"))
    facts |= dict(advantage=log.advantage[step - log.first, row].astype("f4"), trained=log.trained[step - log.first, row])
    kinds = dict(kind="u1", numbers="u2", start="u1", gap="u1", reading="f4")
    np.savez_compressed(OUT, **{k: v.astype(kinds[k]) for k, v in r.items()}, **facts)
    print(len(i), "rows", OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
