"""The guess from the text for Sales-27B: somebody who reads all texts of an episode (own words, customer, tools) and knows what the
three other runs were rewarded. No weights. How often does this reader name the better-rewarded of two episodes?

    python sales_texts.py <folder of sales.py>

Ridge regression on the logarithms of the word counts, everything inside its group of eight; nine settings give 97.4% to 99.0% of
5,980 pairs. The paper prints the best one, which weighs rare words more ("rare words up", ridge .3).

writes  WORK/text/sales.npz: the guess of that setting for every episode"""

import os
import sys
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("WORK", "work"))

SEEDS, MANY, OTHER = ("s0", "s1", "s2", "s23"), 128, 300000  # a word of the customer or a tool gets its number + 300,000


def counts(z):
    own, other = np.isin(z["kind"], (0, 1)), z["kind"] == 2
    use = own | other
    code, often = np.unique((z["episode"][use].astype(np.int64) * 2 + other[use]) * OTHER + z["word"][use], return_counts=True)
    return code // (2 * OTHER), code % (2 * OTHER), often


def centred(z, table, column, wide):
    """word counts and pay of the trained episodes, minus the mean of their group"""
    episode, word, often = table
    x, known = np.zeros((len(z["pay"]), wide), np.float32), column[word] >= 0
    x[episode[known], column[word[known]]] = np.log1p(often[known])
    ok = z["paid"].astype(bool)
    group = np.unique(((np.arange(len(ok)) // MANY) * 100 + z["problem"])[ok], return_inverse=True)[1]
    x, y = x[ok], z["pay"][ok].copy()
    for g in range(group.max() + 1):
        q = np.flatnonzero(group == g)
        x[q] -= x[q].mean(0)
        y[q] -= y[q].mean()
    return x, y, group


def pairs(true, said, group):
    right = of = 0
    for g in range(group.max() + 1):
        q = np.flatnonzero(group == g)
        better, more = true[q][:, None] - true[q][None] > 1e-6, said[q][:, None] - said[q][None]
        right, of = right + (more[better] > 0).sum() + 0.5 * (more[better] == 0).sum(), of + better.sum()
    return np.array([right, of])


def main(folder):
    logs = {s: dict(np.load(folder / f"log {s}.npz")) for s in SEEDS}
    tables = {s: counts(z) for s, z in logs.items()}
    seen = sum(np.bincount(t[1], minlength=2 * OTHER) for t in tables.values())
    words, column = np.flatnonzero(seen >= 20), np.full(2 * OTHER, -1)
    column[words] = np.arange(len(words))
    runs = {s: centred(logs[s], tables[s], column, len(words)) for s in SEEDS}
    size = sum((x.astype(float) ** 2).sum(0) for x, _, _ in runs.values())
    for name, weigh in (
        ("plain", np.ones(len(words))),
        ("rare words up", 1 / np.sqrt(np.maximum(size, 1e-6))),
        ("all words alike", 1 / np.maximum(size, 1e-6)),
    ):
        kernel = {(a, b): (runs[a][0] * weigh.astype(np.float32)) @ runs[b][0].T for a in SEEDS for b in SEEDS}
        for ridge in (0.003, 0.03, 0.3):
            total, kept = np.zeros(2), {}
            for s in SEEDS:
                others = [r for r in SEEDS if r != s]
                k = np.block([[kernel[a, b] for b in others] for a in others])
                k += ridge * np.trace(k) / len(k) * np.eye(len(k), dtype=np.float32)
                said = np.hstack([kernel[s, r] for r in others]) @ np.linalg.solve(k, np.concatenate([runs[r][1] for r in others]))
                total += pairs(runs[s][1], said, runs[s][2])
                z, guess = logs[s], np.full(len(logs[s]["pay"]), np.nan, np.float32)
                guess[z["paid"].astype(bool)] = said
                kept |= {f"{s}|guess": guess, f"{s}|trained": z["paid"], f"{s}|reward": z["pay"], f"{s}|prompt": z["problem"]}
            print(f"{name:16s} ridge {ridge}: {total[0] / total[1]:.4f} of {int(total[1])} pairs", flush=True)
            if (name, ridge) == ("rare words up", 0.3):
                (WORK / "text").mkdir(parents=True, exist_ok=True)
                np.savez_compressed(WORK / "text" / "sales.npz", **kept)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
