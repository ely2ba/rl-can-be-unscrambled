"""Check of the sums (no new result): for a few false logs of a development run the answer is calculated once more, directly and without the shortcuts of twologs.py and twologs_late.py.
Every column is added up response by response from the false log itself (learned_anew.false_log); the other words of the list enter as noise that goes together: covariance of the rows = 1 / weight + size^2 x Z Z'.
Direction, row weights, course and size of the other words come from the true log, as in the main number. The stored answers have to come out.
    python check_direct.py <run> <folder with <run>_C.npz> <place> [<place> ...]        place: number of the word among the 200"""
import sys
from pathlib import Path

from twologs_late import pick
from late import J, LateWorld
from base import hold, say
from learned_anew import false_log, products
import numpy as np
import twologs
from twosums import Words
from world import kind, loglen, value


def columns(W, run, true, wd):
    """all columns of the false log that `run` holds, with the course and the direction of W: kinds (and what the pay holds beyond them, nothing for a struck-out success), length, words"""
    K, L, Z = np.zeros((J, 2 * W.n + 1)), np.zeros((J, 1)), np.zeros((J, wd.n))
    for i, t in run.table.items():
        if not t.on.any():
            continue
        V = t.V.astype(float) * W.factor(t)[t.on, None]
        k, P, was = kind(t, W.n), np.zeros((t.N, 2 * W.n + 1)), true.table[i]
        P[np.arange(t.N), k] = 1
        if W.graded:
            P[:, -1] = np.where(was.r > t.r, 0., was.pay - value(run, W.n)[kind(was, W.n)])
        A = (hold(t, wd.column, wd.n) > 0).astype(float)
        A -= (np.add.reduceat(A[np.argsort(t.g, kind="stable")], np.r_[0, np.cumsum(np.bincount(t.g))[:-1]], 0) / np.bincount(t.g)[:, None])[t.g]
        for M, X in ((K, P), (L, loglen(t)[:, None]), (Z, A)):
            M += V.T @ W.centered(t, X)[t.on]
    return K, L, Z


def main(name, folder, places):
    run = pick(name)
    wd, W, old = Words(run), LateWorld(run, 0, run.last, course=True), np.load(Path(folder) / f"{name}_C.npz")
    A = twologs.Answer(W, wd, products(W, wd))
    t2 = A.t2
    say("log as it is, all %d words: largest difference between the answers of learned_anew.py and the stored ones %.4f" % (wd.n, np.abs(A.z0 - old["z0"]).max()))
    for i in places:
        j = int(wd.J[i])
        K, L, Z = columns(W, false_log(run, int(wd.c[j]))[0], run, wd)
        x, others = Z[:, j], np.delete(Z, j, 1)
        C = np.linalg.cholesky(np.diag(1 / W.w) + t2 * others @ others.T)
        X = np.linalg.solve(C, np.c_[K[:, np.abs(K).sum(0) > 0], L, W.C])
        U, size, _ = np.linalg.svd(X / np.sqrt((X ** 2).sum(0)), full_matrices=False)
        U = U[:, size > 1e-4 * size[0]]                                    # the kinds together are the push of all alike: one column too many
        x, y = np.linalg.solve(C, x), np.linalg.solve(C, W.y)
        x -= U @ (U.T @ x)
        z = (x @ y) / np.sqrt(x @ x)
        say("word %d (place %d): stored %.3f, directly %.3f" % (wd.c[j], i, old["z"][i], z))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3:]])
