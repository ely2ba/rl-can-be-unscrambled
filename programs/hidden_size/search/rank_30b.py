"""Section 6.7 and Appendix K: where does a hidden penalty stand in the list of all words?

    WORK=... python rank_30b.py            about 4 minutes, 0.6 GB

Reads search_30b/out_<run>_<first>_<last>.npz (tables_30b.py): for the change of the weights between two
checkpoints the normal equations of a regression on all words at once, G = X'WX, b = X'Wr, and H, what a penalty of
one reward on each word would add to b. Words are kept near zero by a prior whose width is found by likelihood.
Writes search_30b/rank_<run>_<first>_<last>.npz: z of every word in the untouched run, and for penalties of 0.1,
0.25 and 0.5 of a reward on every word in turn its place in the list, its z and the size that is read."""

import os
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("WORK", "work")) / "search_30b"
PAIRS = ((1, 0, 200), (2, 0, 130))  # run, first and last checkpoint
SIZES = (-0.1, -0.25, -0.5)


def prior(G, b, unit):
    """variance of the words' weights with the highest likelihood"""
    values, vectors = np.linalg.eigh(G)
    z, values = vectors.T @ b, np.maximum(values, 0)
    likelihood = lambda t: -0.5 * np.log1p(t * values).sum() + 0.5 * (z**2 / (values + 1 / t)).sum()
    return max((likelihood(t), t) for t in np.geomspace(1e-6, 1, 61) * unit**2)[1]


def main():
    for run, first, last in PAIRS:
        with np.load(WORK / f"out_{run}_{first}_{last}.npz") as o:
            G, b, H, unit = o["G"], o["b"], o["H"], float(o["unit"])
        listed = np.load(WORK / f"cand_{run}.npz")
        t = prior(G, b, unit)
        A = np.linalg.inv(G + np.eye(len(G)) / t)
        del G
        d = np.diag(A).copy()
        free = 1 - d / t  # every word free in turn, all others held by the prior
        weight = lambda x: x / free[:, None] / unit
        z = lambda x: x / np.sqrt(d * free)[:, None]
        n, out = len(b), {}
        out["z"] = z((A @ b)[:, None])[:, 0]
        for size in SIZES:
            place, own, read = np.zeros(n, int), np.zeros(n), np.zeros(n)
            for lo in range(0, n, 500):
                j = np.arange(lo, min(lo + 500, n))
                x = A @ (b[:, None] + size * unit * H[:, j])
                a, k = np.abs(z(x)), np.arange(len(j))
                own[j], read[j] = z(x)[j, k], weight(x)[j, k]
                place[j] = (a > a[j, k]).sum(0) + 1
            out |= {f"place{size}": place, f"own{size}": own, f"read{size}": read}
            print(run, size, "first", round((place == 1).mean(), 3), flush=True)
        print("   loudest without a penalty", np.abs(out["z"]).max().round(2))
        np.savez_compressed(WORK / f"rank_{run}_{first}_{last}.npz", word=listed["word"], share=listed["share"], **out)


if __name__ == "__main__":
    main()
