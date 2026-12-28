"""The reading direction from one change alone, inside the 24 stored directions. A module."""

from core import *


def d1(log, Y, s2, rows, xc, n=3000):
    """main axis of the centred changes of the n most written words among the rows, every row in units of its own size; sign by the claimed pay"""
    top = rows[np.argsort(-log.holders[log.words[rows]], kind="stable")[:n]]
    z = Y[top] / np.sqrt(s2[top])[:, None]
    w, U = np.linalg.eigh(np.cov(z.T))
    a = U[:, -1]
    c = np.corrcoef(xc[top], Y[top] @ a)[0, 1]
    return a * np.sign(c), w[::-1]


def d2(Y, xc, C, parts, rows, a0, it=2):
    """mix of the 24 that carries the claimed pay best: inverse covariance of the rest x loadings; weights from the reading along the present direction"""
    a = a0
    for _ in range(it):
        y = Y[rows] @ a
        X = np.c_[xc[rows], C[rows]]
        w, _, _ = robust(X, y, parts[rows])
        B = wls(X, Y[rows], w)
        R = Y[rows] - X @ B
        K = (R * w[:, None]).T @ R / w.sum()
        a = np.linalg.solve(K + 1e-9 * np.trace(K) * np.eye(24), B[0])
        a /= np.linalg.norm(a)
    return a
