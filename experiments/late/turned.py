"""AFTERWARDS. Did the reading direction turn during the main run? The test reads the 640 numbers of a row (20 matrices x 32 ranks) with ONE direction for all 390 steps. If the pay of late steps went into other ranks than the pay of early steps,
that one direction reads the late steps weakly, and the correction over time gives them little weight although their push is there.
The change of the whole run (step 390 minus start) is explained by the claimed pay in separate stretches of steps, each times learning rate, Adam and arrival, beside log length and the three common pushes. Every stretch gets its own list
of 640 loadings. Compared are their sizes and the angles between them, in two kinds of units: those of the test (inverse covariance of the rest, with the ridge of late.one_column), and plainly (every one of the 640 numbers divided by its
own scatter). The noise of the loadings would blur both; so the rows are split into two halves at random, one factor of every product comes from the one half and one from the other (20 splits, averaged). Error: leave one fortieth of the
rows out at a time.
    python turned.py <run> <folder for the result> <first step of every stretch> ...        e.g. tests32 out 1 101 151 201 251 301"""
import json
import sys
from pathlib import Path

from twologs_late import pick
from late import J, RIDGE, LateWorld
from base import say
import numpy as np
from world import loglen

PARTS, SPLITS = 40, 20


def columns(run, W, first):
    """rows x (claimed pay of every stretch, log length, pushed by all alike, by length, by the questions with a success)"""
    m, X = len(first), np.zeros((J, len(first) + 4))
    for t in run.table.values():
        T = run.arrived(t, run.a, run.last)
        if not t.on.any() or np.abs(T).max() < 1e-9:
            continue
        V, P = t.V.astype(float) * T[t.on, None], np.zeros((t.N, m + 1))
        P[:, max(np.searchsorted(first, t.k, "right") - 1, 0)], P[:, m] = run.claimed(t), loglen(t)
        X += V.T @ np.c_[W.centered(t, P), np.ones(t.N), t.L / 1000, t.S > 0][t.on]
    return X


def products(XX, XY, M, m, use, lots):
    """loadings of the stretches from one half times those from the other -> [m, m]"""
    G = np.zeros((m, m))
    for lot in lots:
        lot = lot[np.isin(lot, use)]
        A, B = (np.linalg.solve(XX[h].sum(0), XY[h].sum(0))[:m] for h in (lot[:len(lot) // 2], lot[len(lot) // 2:]))
        G += A @ M @ B.T / len(lots)
    return (G + G.T) / 2


def numbers(G):
    """size of every stretch's loadings against the first two hundred steps' largest, and cosines"""
    size = np.sqrt(np.maximum(np.diag(G), 1e-12))
    return np.r_[size, (G / size[:, None] / size)[np.triu_indices(len(G), 1)]]


def main(name, folder, first):
    run = pick(name)
    W, m = LateWorld(run, 0, run.last, course=True), len(first)
    w = np.zeros(J)
    w[W.q] = W.w
    X, Y = columns(run, W, np.array(first)), run.Y
    e = np.sqrt((X ** 2 * w[:, None]).sum(0))
    e[:m] = np.sqrt((X[:, :m] ** 2 * w[:, None]).sum() / m)                 # one unit for all stretches: their sizes are to be compared
    X, part = X / e, np.arange(J) % PARTS
    XX, XY = (np.stack([(X[part == i] * w[part == i, None]).T @ Z[part == i] for i in range(PARTS)]) for Z in (X, Y))
    R = Y - X @ np.linalg.solve(XX.sum(0), XY.sum(0))
    K = (R * w[:, None]).T @ R / w.sum()
    units = {"units of the test": np.linalg.inv(K + RIDGE * np.trace(K) / len(K) * np.eye(len(K))), "plain units": np.diag(1 / np.diag(K))}
    dice = np.random.default_rng(1)
    lots = [dice.permutation(PARTS) for _ in range(SPLITS)]
    names, share = ["%d to %d" % (a, b - 1) for a, b in zip(first, list(first[1:]) + [run.last + 1])], (X[:, :m] ** 2 * w[:, None]).sum(0) / m
    out = dict(names=names, share=share.tolist())
    say(run.name, "| loadings of the claimed pay in 640 numbers, by stretch of steps: size for the same push (largest = 1), share of the squared push")
    for unit, M in units.items():
        all_ = numbers(products(XX, XY, M, m, np.arange(PARTS), lots))
        left = np.stack([numbers(products(XX, XY, M, m, np.delete(np.arange(PARTS), i), lots)) for i in range(PARTS)])
        err, top = np.sqrt((PARTS - 1) / PARTS * ((left - left.mean(0)) ** 2).sum(0)), all_[:m].max()
        print("   ---", unit)
        for i, n in enumerate(names):
            print("   steps %-10s size %.2f +- %.2f   share of the squared push %.0f %%" % (n, all_[i] / top, err[i] / top, 100 * share[i]))
        print("   cosine between the loadings of two stretches (1: same direction)")
        for k, (i, j) in enumerate(zip(*np.triu_indices(m, 1))):
            print("   %-10s and %-10s %.2f +- %.2f" % (names[i], names[j], all_[m + k], err[m + k]))
        out[unit] = dict(size=(all_[:m] / top).tolist(), size_err=(err[:m] / top).tolist(), cosine=all_[m:].tolist(), cosine_err=err[m:].tolist())
    (Path(folder) / f"turned_{name}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3:]])
