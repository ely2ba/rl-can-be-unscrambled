"""My test with one reading direction for every stretch of steps, the other words of the list as small random effects, false logs in five kinds (all, half, a quarter of the successes; only
those after / up to a given step), true logs X.
    python own2.py <main|run3> <layers> <version of the running size> <clip or 0> <last step of every stretch, comma> [split] [learned course: 0/1]
The table Y (5120 rows x 640 numbers) = sum over stretches p of P_p b_p' + common pushes with free loadings + sum over words j of u_j sum_p H_jp b_p' + noise (rows: variance v_i, columns:
covariance K).
With G = b' K^-1 b (stretches x stretches, G = R'R) this is an ordinary regression with (stretches x 5120) rows and one unknown per word. Loadings and K of a row come from the other nine
tenths of the rows.
"""

import sys
from run_own import *


def build(run, F, ends, sets, seeds=(1,), extra=None):
    m, W, G, R = len(ends), len(run.words), len(run.size), run.R
    piece = np.minimum(np.searchsorted(ends, run.step), m - 1)
    l = np.log(np.maximum(run.n, 1))[:, None]
    alive = np.bincount(run.g, run.ok, G)[run.g][:, None] > 0
    N = [np.ones((R, 1)), run.n[:, None] / 1000.0, run.centred(l), alive]
    if extra is not None:
        N.append(extra)
    N = np.concatenate(N, 1).astype(np.float32)
    D = []
    for _, h in sets:
        M = np.zeros((G, h.shape[1]), np.float32)
        np.add.at(M, run.g, h.astype(np.float32))
        D.append((h - M[run.g] / 16).astype(np.float16))
    D = np.concatenate(D, 1)
    H = run.centred(run.H, half=True)
    X = [run.centred(swap(run, s), half=True) for s in seeds]
    CP, CN, CD, CH, CX, SS = (
        np.zeros((m, J), np.float32),
        np.zeros((J, N.shape[1]), np.float32),
        np.zeros((m, J, D.shape[1]), np.float32),
        np.zeros((m, J, W), np.float32),
        np.zeros((len(seeds), m, J, W), np.float32),
        np.zeros((J, J), np.float32),
    )
    for i, v in run.chunks():
        U = v * F[run.step[i] - 1]
        SS += U.T @ U
        CN += U.T @ N[i]
        for p in np.unique(piece[i]):
            k = piece[i] == p
            T = U[k].T
            CP[p] += T @ run.pay[i][k].astype(np.float32)
            CD[p] += T @ D[i][k].astype(np.float32)
            CH[p] += T @ H[i][k].astype(np.float32)
            for a, x in enumerate(X):
                CX[a, p] += T @ x[i][k].astype(np.float32)
    del H, X, D, U, v, T
    SS /= np.float32(np.trace(SS) / J)
    lam, Q = torch.linalg.eigh(torch.from_numpy(SS))
    del SS
    lam, Q = np.maximum(lam.numpy()[::-1].astype(float), 0), Q.numpy()[:, ::-1].copy()
    for M in (CD, CH, *CX):
        for p in range(m):
            for lo in range(0, M.shape[2], 500):
                M[p][:, lo : lo + 500] = Q.T @ M[p][:, lo : lo + 500]
    return dict(P=(CP @ Q).T.astype(float), N=(Q.T @ CN).astype(float), D=CD, H=CH, X=CX, lam=lam, Q=Q)


def read(Y, B, m, w, folds=10, ridge=1.0):
    """rows read with the direction of every stretch, and G = b' K^-1 b"""
    part = np.random.default_rng(0).permutation(J) % folds
    A = [((B[part == i] * w[part == i, None]).T @ B[part == i], (B[part == i] * w[part == i, None]).T @ Y[part == i], (Y[part == i] * w[part == i, None]).T @ Y[part == i]) for i in range(folds)]
    T = [sum(a[k] for a in A) for k in range(3)]
    Z, GB = np.zeros((J, m)), np.zeros((m, m))
    for i in range(folds):
        xx, xy, yy = (T[k] - A[i][k] for k in range(3))
        d = np.sqrt(np.diag(xx))
        b = np.linalg.solve(xx / d[:, None] / d, xy / d[:, None]) / d[:, None]
        K = (yy - b.T @ xx @ b) / w[part != i].sum()
        K = K + ridge * np.trace(K) / len(K) * np.eye(len(K))
        g = np.linalg.solve(K, b[:m].T)
        Z[part == i] = Y[part == i] @ g
        GB += b[:m] @ g / folds
    return Z, (GB + GB.T) / 2
