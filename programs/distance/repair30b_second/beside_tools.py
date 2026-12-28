"""Repair-30B, second program: each of 600 words with the 599 others beside it, every one of them held near zero. A module."""

import numpy as np


def solve_all(G, b, H, t2):
    """for each j: weight of j (free) with all others held near 0 by 1/t2; and what a push H[:,j] would read"""
    n = len(b)
    Ai = np.linalg.inv(G + np.eye(n) / t2)
    c = np.zeros(n)
    r = np.zeros(n)
    d = 1 / t2
    x = Ai @ b
    for j in range(n):
        v = Ai[:, j]
        k = 1 - d * v[j]
        c[j] = x[j] + d * v[j] * x[j] / k
        y = v @ H[:, j]
        r[j] = y + d * v[j] * y / k  # taking the brake off column j is a change of rank one
    return c, r


def size_of_weights(G, b, un):
    ev, Q = np.linalg.eigh(G)
    z = Q.T @ b
    ev = np.maximum(ev, 0)
    return max((-0.5 * np.log1p(t * ev).sum() + 0.5 * (z**2 / (ev + 1 / t)).sum(), t) for t in np.geomspace(1e-6, 1, 61) * un**2)[1]
