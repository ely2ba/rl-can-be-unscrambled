"""The second program, second half: the estimator. The first half, with the explanation of the model, is own_data.py. (One program in the working folder; cut in two for the repository.)"""

from own_data import *


def direction(Y, X, w, folds=10, ridge=1.0, seed=0, rounds=1):
    """one column out of many: every row is read with a direction learned from other rows (inverse covariance of the rest x loadings of the first column of X)"""
    part = np.random.default_rng(seed).permutation(J) % folds
    y = np.zeros(J)
    A = [((X[part == i] * w[part == i, None]).T @ X[part == i], (X[part == i] * w[part == i, None]).T @ Y[part == i], (Y[part == i] * w[part == i, None]).T @ Y[part == i]) for i in range(folds)]
    T = [sum(a[k] for a in A) for k in range(3)]
    for i in range(folds):
        xx, xy, yy = (T[k] - A[i][k] for k in range(3))
        d = np.sqrt(np.diag(xx))
        b = np.linalg.solve(xx / d[:, None] / d, xy / d[:, None]) / d[:, None]
        K = (yy - b.T @ xx @ b) / w[part != i].sum()
        a = np.linalg.solve(K + ridge * np.trace(K) / len(K) * np.eye(len(K)), b[0])
        y[part == i] = Y[part == i] @ a / (a @ b[0])
    return y


def profile(y, X, var):
    """log likelihood of y with fixed columns X and variances var (up to one factor)"""
    w = 1 / var
    M = (X * w[:, None]).T @ X
    d = np.sqrt(np.diag(M))
    b = np.linalg.solve(M / d[:, None] / d, (X * w[:, None]).T @ y / d) / d
    r = y - X @ b
    s2 = (w * r**2).sum() / (len(y) - X.shape[1])
    return -0.5 * (np.log(var).sum() + (len(y) - X.shape[1]) * np.log(s2)), s2, r


def variance(y, X, lam):
    """sigma^2 + tau^2 lam: the ratio by likelihood; scaled so that the residuals have variance 1 x var"""
    best = max((profile(y, X, 1 + r * lam / lam.mean())[0], r) for r in np.r_[0, np.geomspace(1e-3, 1e3, 49)])
    var = 1 + best[1] * lam / lam.mean()
    return var * profile(y, X, var)[1], best[1]


class Answer:
    """whitened columns; answers for words, false logs, swapped words"""

    def __init__(s, fr, y, var, t2=None, grid=np.geomspace(1e-7, 1e-1, 25), base=None):
        s.fr, H = fr, fr.block("H")
        base = np.c_[fr.block("P"), fr.block("N")] if base is None else base
        s.h2 = (H**2 / var[:, None]).sum(0).mean()
        s.t2 = 0.0
        yw, Bw, Hw = y / np.sqrt(var), base / np.sqrt(var)[:, None], H / np.sqrt(var)[:, None]
        L = None
        if t2 is None or t2 > 0:
            G = torch.from_numpy(Hw @ Hw.T)

            def like(t):
                L = t * G
                L.diagonal().add_(1.0)
                L = torch.linalg.cholesky(L)
                a = torch.linalg.solve_triangular(L, torch.from_numpy(np.c_[yw, Bw]), upper=False).numpy()
                q, x = a[:, 0], a[:, 1:]
                d = np.sqrt((x**2).sum(0))
                x = x / d
                r = q - x @ np.linalg.lstsq(x, q, rcond=None)[0]
                n = J - x.shape[1]
                return float(-L.diagonal().log().sum() - 0.5 * n * np.log((r @ r) / n)), L, (r @ r) / n

            if t2 is None:
                g, memo = grid / s.h2 * 100, {}
                f = lambda i: memo.setdefault(i, like(g[i])[0])
                i = len(g) // 2
                while True:
                    if i + 1 < len(g) and f(i + 1) > f(i):
                        i += 1
                    elif i > 0 and f(i - 1) > f(i):
                        i -= 1
                    else:
                        break
                t2 = g[i]
            _, L, s2 = like(t2)
            s.t2, s.s2 = t2, s2
            del G, Hw, Bw, H
            r = 1 / np.sqrt(var)
            s.y = torch.linalg.solve_triangular(L, torch.from_numpy(yw[:, None]), upper=False).numpy()[:, 0] / np.sqrt(s2)
            s.C = np.zeros_like(fr.C)
            for lo in range(0, fr.C.shape[1], 500):
                s.C[:, lo : lo + 500] = torch.linalg.solve_triangular(L, torch.from_numpy(fr.C[:, lo : lo + 500] * r[:, None]), upper=False).numpy() / np.sqrt(s2)
        else:
            s.y, s.s2 = yw, 1.0
            s.C = (fr.C / np.sqrt(var)[:, None]).astype(np.float32)
        s.B = s.C[:, np.r_[fr.at["P"], fr.at["N"]]].astype(float)

    def ask(s, H, own=None, D=None):
        """standard errors of the columns H beside the base; own: number of the word that leaves the list of the others; D: what the false log takes from the claimed pay, one column each"""
        z, share = np.zeros(H.shape[1]), np.zeros(H.shape[1])
        t = s.t2 * 1.0  # variance of a word's effect in units of y / sqrt(var); columns are divided by sqrt(s2), y too
        W = s.C[:, s.fr.at["H"]]
        for j in range(H.shape[1]):
            B = s.B if D is None else np.c_[s.B[:, 0] - D[:, j], s.B[:, 1:]]
            X = np.c_[B, H[:, j].astype(float), s.y]
            M = X.T @ X
            if own is not None and t > 0:
                h = W[:, own[j]].astype(float)
                c, k = X.T @ h, 1 - t * s.s2 * (h @ h)
                M = M + t * s.s2 * np.outer(c, c) / k
            d = np.sqrt(np.diag(M))
            M = M / d[:, None] / d
            p = B.shape[1]
            K = np.linalg.solve(M[:p, :p], M[:p, p:])
            R = M[p:, p:] - M[p:, :p] @ K
            z[j], share[j] = R[0, 1] / np.sqrt(max(R[0, 0], 1e-12)) * d[p + 1], R[0, 0]
        return z, share
