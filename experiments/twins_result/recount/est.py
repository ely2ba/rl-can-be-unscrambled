"""My own reading of the output matrix: along the direction that the claimed success itself moves the rows, regress the movement of every row on the summed pushes of success and of the marks."""

import numpy as np, sys
from base import *


def adam_weights(K, b1=0.9):
    """how much a push of step j counts in the end, if the size of the pushes stays the same: the first steps count more because Adam starts afresh"""
    s = np.zeros(K)
    for j in range(1, K + 1):
        s[j - 1] = sum((1 - b1) * b1 ** (k - j) / (1 - b1**k) for k in range(j, K + 1))
    return s


def solve(X, y, w):
    A = X.T * w
    H = np.linalg.inv(A @ X)
    b = H @ (A @ y)
    e = y - X @ b
    M = X.T * w * e  # sandwich: every row counts as one independent observation
    return b, H @ (M @ M.T) @ H, e


def read(B, P, Q, n, flat=False, least=10, leave=(), rounds=6, extra=None, full=False, start=None):
    """B rows x 32, P rows x marks x steps (first mark: success), -> readings in successes of all marks but the first, standard errors.
    flat: all steps count alike (somebody who does not know the optimizer)"""
    K = P.shape[2]
    s = np.ones(K) if flat else adam_weights(K)
    s = s / s.mean()
    ok = (n >= least) & (Q.sum(1) > 1e-10)
    ok[list(leave)] = False
    b, p, q, cnt = B[ok], P[ok], Q[ok], n[ok]
    nz = q.sum(1) * 0.15 / K  # variance of a push if signs were random (variance of the advantage about 0.15)
    F0 = p[:, 0]
    t = F0.sum(1) / np.sqrt(q.sum(1))
    d = (np.tanh(t)[:, None] * b).sum(0)  # direction from the claimed success alone
    d /= np.linalg.norm(d)
    y = b @ d
    th = np.zeros(p.shape[1]) if start is None else start.copy()
    th[0] = 1
    w = np.ones(len(y))
    cls = np.digitize(cnt, [20, 40, 80, 160, 320, 640, 1280])
    for r in range(rounds):
        F = np.einsum("vjk,j->vk", p, th)
        g = 1 / np.sqrt((F**2).mean(1) + 0.05 * nz * 1)  # Adam divides by the usual size of a row's own pushes
        X = np.einsum("vjk,k->vj", p, s) * g[:, None]
        X1 = np.c_[X, np.ones(len(y)), g * np.sqrt(nz)]
        c, V, e = solve(X1, y, w)
        J = X.shape[1]
        th = np.r_[1, c[1:J] / c[0]]
        for k in range(cls.max() + 1):  # noise of a row by how often its token was written
            i = cls == k
            if i.sum() > 20:
                w[i] = 1 / np.mean(e[i] ** 2)
    D = np.c_[-c[1:J] / c[0] ** 2, np.eye(J - 1) / c[0]]
    se = np.sqrt(np.einsum("ij,jk,ik->i", D, V[:J, :J], D))
    if full:
        return (
            th[1:],
            se,
            dict(
                d=d,
                c=c,
                y=y,
                X=X,
                e=e,
                w=w,
                ok=ok,
                r2=1 - (w * e**2).sum() / (w * (y - np.average(y, weights=w)) ** 2).sum(),
                t0=c[0] / np.sqrt(V[0, 0]),
            ),
        )
    return th[1:], se
