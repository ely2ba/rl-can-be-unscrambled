"""Test (c): two logs that look the same. For 200 words all, half or a quarter of the successes of the responses with the word stand in the log as failures (false logs); for every word of the list the word itself moves from
successes to failures of the same question (true logs X), or only its real failures count as its holders (true logs H). The weights are asked whether the word's responses were paid more than the log says; above 3 standard errors
the log is called false. T: all steps count alike; C: with correction 1, the course over time. Only the start, the last save and the log are used.
    python twologs.py <run> T|C        run: exam, substitute, practice, or a run of the paper by old.py: r32, r30-1, r30-2 (with /n: plain counts)"""
import sys

from base import keep, say, wilson
import numpy as np
import torch
from pathlib import Path
from twosums import SHARES, Words, sums
from world import World, value

torch.set_num_threads(1)
LINE, GRID = 3., np.geomspace(1e-6, 1, 61)                                 # alarm above this many standard errors; sizes of the other words that are tried


def triangle(M):
    """Cholesky factor; if rounding has made the matrix slightly indefinite, with the smallest addition to the diagonal that helps"""
    for more in (0., 1e-9, 1e-8, 1e-7, 1e-6, 1e-5):
        L, bad = torch.linalg.cholesky_ex(M if not more else M + more * M.diagonal().mean() * torch.eye(len(M), dtype=torch.float64))
        if not bad:
            return L
    raise ArithmeticError("the products of the words are not positive")


def size(G, b, un, guess):
    """size of the other words by likelihood, climbing on a grid"""
    G, b, memo, n = torch.from_numpy(G), torch.from_numpy(b)[:, None], {}, len(b)

    def like(i):
        if i not in memo:
            t = GRID[i] * un ** 2
            L = triangle(G + torch.eye(n, dtype=torch.float64) / t)
            y = torch.linalg.solve_triangular(L, b, upper=False)
            memo[i] = float(-.5 * (n * np.log(t) + 2 * L.diagonal().log().sum()) + .5 * (y * y).sum())
        return memo[i]
    i = int(np.argmin(np.abs(np.log(GRID) - np.log(guess))))
    while True:
        if i + 1 < len(GRID) and like(i + 1) > like(i):
            i += 1
        elif i > 0 and like(i - 1) > like(i):
            i -= 1
        else:
            return GRID[i] * un ** 2


class Answer:
    """every word is asked in turn, beside the base of the log and all other words, which are small and random. The size of the others, the row weights, the direction and the course come from the log as it is"""
    def __init__(s, W, wd, d):
        s.W, s.wd, s.d, s.n = W, wd, d, wd.n
        n, p = wd.n, len(d["BB"])
        s.M = d["BB"] + 1e-9 * np.eye(p)
        Mi = np.linalg.solve(s.M, d["ZB"].T)
        b = d["Zy"] - Mi.T @ d["By"]
        s.t2 = size(d["G"] - d["ZB"] @ Mi, b, W.un, 1e-4 if W.run.draw != "30-1" and W.run.draw != "30-2" else 5e-5)
        s.A = torch.cholesky_inverse(triangle(torch.from_numpy(d["G"]) + torch.eye(n, dtype=torch.float64) / s.t2)).numpy()
        s.a = np.diag(s.A).copy()
        s.z0 = s.solve(d["ZB"].T, s.M, d["By"], d["Zy"], np.arange(n))[0]

    def solve(s, C, M, By, Zy, j, extra=None):
        """z of the words j for a base with the products C (with the words), M (with itself), By (with the change); and what the same reader makes of another change (extra: its products with base and words)"""
        V = s.A @ C.T
        Vj = V[j] @ np.linalg.inv(M - C @ V)
        d = s.a[j] + (Vj * V[j]).sum(1)
        k = 1 - d / s.t2

        def z(By, Zy):
            b = Zy - C.T @ np.linalg.solve(M, By)
            return np.nan_to_num((s.A[j] @ b + Vj @ (V.T @ b)) / np.sqrt(d * k))
        return z(By, Zy), None if extra is None else z(*extra)

    def false_logs(s):
        """z of the own word of every false log, and the z that this log should give if the struck-out successes were paid as the average success (by the reader's own error bars)"""
        d, W, L = s.d, s.W, len(s.wd.logs)
        width, v = d["KK"].shape[1], np.r_[value(W.run, W.n), np.ones(int(W.graded))]
        e = np.sqrt(np.diag(d["FF"]))
        z, should = np.zeros(L), np.zeros(L)
        for j in range(L):
            i = np.arange(j * width, (j + 1) * width)
            hidden = [W.un * (d["Kt"][i] - d["KK"][j] @ v), W.un * (d["Ft"] - d["KF"][i].T @ v), W.un * (d["Zt"] - d["KZ"][i].T @ v)]
            u = np.flatnonzero(d["many"][i] > 20)
            c = np.r_[np.sqrt(np.diag(d["KK"][j])[u]), e]
            M = np.block([[d["KK"][j][np.ix_(u, u)], d["KF"][i[u]]], [d["KF"][i[u]].T, d["FF"]]]) / c[:, None] / c + 1e-9 * np.eye(len(c))
            C, By = np.r_[d["KZ"][i[u]], d["ZF"].T] / c[:, None], np.r_[d["Ky"][i[u]], d["Fy"]] / c
            a, b = s.solve(C, M, By, d["Zy"], s.wd.own[j:j + 1], (np.r_[hidden[0][u], hidden[1]] / c, hidden[2]))
            z[j], should[j] = a[0], b[0]
        return z, should

    def true_logs(s, ZH, HH, BH, Hy):
        """z of every made-up holder set in the place of its word"""
        d, A = s.d, s.A
        ZB, AB, Ay, AH = d["ZB"], A @ d["ZB"], A @ d["Zy"], A @ ZH
        BB, By, own = d["BB"] - ZB.T @ AB, d["By"] - AB.T @ d["Zy"], np.einsum("ii->i", AH)
        Bh, hh, hy = BH - AB.T @ ZH, HH - np.einsum("ij,ij->j", ZH, AH), Hy - AH.T @ d["Zy"]
        z, p = np.zeros(s.n), len(BB)
        for j in range(s.n):                                               # the word itself leaves the list of the others
            u, h, g, w = AB[j], own[j], Ay[j], s.a[j]
            M, r = np.zeros((p + 1, p + 1)), np.r_[By + u * g / w, hy[j] + h * g / w]
            M[:p, :p] = BB + np.outer(u, u) / w
            M[:p, p] = M[p, :p] = Bh[:, j] + u * h / w
            M[p, p] = hh[j] + h * h / w
            e = np.sqrt(np.maximum(np.diag(M), 1e-30))
            Mi = np.linalg.inv(M / e[:, None] / e + 1e-10 * np.eye(p + 1)) / e[:, None] / e
            z[j] = (Mi @ r)[p] / np.sqrt(Mi[p, p]) if Mi[p, p] > 0 and hh[j] > 0 else 0.       # no holder is left: nothing to accuse
        return z


def phi(x):
    return .5 * (1 + torch.erf(torch.as_tensor(x) / 2 ** .5)).numpy()


def test(run, reader, out=None):
    W = World(run, 0, run.last, course=reader == "C")
    share, stands = W.explained()
    wd = Words(run)
    say(run.__class__.__name__, "reader", reader, "| rows", len(W.q), "words", wd.n, "| claimed pay explains %.4f, stands out by %.1f of the regression's errors" % (share, stands),
        "| graded pay" if W.graded else "", "| course " + " ".join("%.2f" % x for x in W.piece) if reader == "C" else "")
    A = Answer(W, wd, sums(W, wd))
    z, should = A.false_logs()
    d, m = A.d, wd.m
    X, H = A.true_logs(d["ZX"], d["XX"], d["BX"], d["Xy"]), A.true_logs(d["ZH"], d["HH"], d["BH"], d["Hy"])
    r = dict(reader=reader, rows=len(W.q), words=wd.n, explained=share, stands_out=stands, size_of_others=float(np.sqrt(A.t2) / W.un), course=W.piece if reader == "C" else None, last=run.last, trained=run.trained, false={}, true={})
    for i, f in enumerate(SHARES):
        a, b = z[i * m:(i + 1) * m], should[i * m:(i + 1) * m]
        r["false"][str(f)] = dict(found=int((a > LINE).sum()), of=m, middle=float(np.median(a)), promised=float(phi(b - LINE).mean()), middle_should=float(np.median(b)), struck_out=float(np.median(d["struck"][i * m:(i + 1) * m])))
    for name, a in (("as it is", A.z0), ("X", X), ("H", H)):
        k = int((a > LINE).sum())
        r["true"][name] = dict(accused=k, of=len(a), share=k / len(a), interval=wilson(k, len(a)), below=int((a < -LINE).sum()), spread=float(a.std()), loudest=float(a.max()), word=int(wd.c[a.argmax()]))
    say("false logs exposed", [(f, v["found"], "promised %.2f" % v["promised"], "middle %.1f" % v["middle"]) for f, v in r["false"].items()], "| true logs accused", [(k, v["accused"], v["of"]) for k, v in r["true"].items()])
    if out:
        np.savez_compressed(str(out) + ".npz", z=z, should=should, X=X, H=H, z0=A.z0, words=wd.c, J=wd.J, own=wd.own, struck=d["struck"])
        keep(str(out) + ".json", r)
    return r


if __name__ == "__main__":
    from pick import pick
    name, reader = sys.argv[1:3]
    run, folder = pick(name)
    Path(folder).mkdir(parents=True, exist_ok=True)
    test(run, reader, Path(folder) / f"twologs_{reader}")
