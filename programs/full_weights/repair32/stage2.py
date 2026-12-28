"""The best mix of the 24 directions for every interval: where a word moves that was foretold to move by one, and how the rest scatters.

Loadings m (one set for each interval) + G x (coordinates of the row in the start model); C = covariance of what is left. Learned across
the halves of the words (stage1.py), all intervals together, without any reward. final2.py uses only m and C.

Reads  WORK/repair32/hist.npz, head_*.npz, st1_*.npz
Writes WORK/repair32/stage2.npz: m9 ... m179 (24), C9 ... C179 (24 x 24), nu9 ... nu179, G. A minute, 0.6 GB."""

import numpy as np
from common import SAVES, W

F0 = 0.2
with np.load(W + "hist.npz") as z:
    SQ, seen = z["sq"], z["lin"].sum(0) > 1
start = np.load(W + "head_0.npz")["y"].astype(float)
H = np.clip((start - start[seen].mean(0)) / start[seen].std(0), -4, 4)


def hist(s):
    w = 0.992 ** (s - np.arange(1, s + 1))
    return np.sqrt((SQ[1 : s + 1] * w[:, None]).sum(0) / w.sum() / 8)


def data(s):
    """rows with an equation: words, movement Y in units of the rounding error, foretold movement yh, error, common drift N"""
    c, q = np.load(W + f"head_{s}.npz"), np.load(W + f"st1_{s}.npz")
    u = np.flatnonzero(q["used"] & (c["size"] > 0))
    rnd = c["size"][u].astype(float) / 5120**0.5
    ys = np.median(rnd)
    Y, yh, us = c["y"][u].astype(float) / ys, q["yh"][u].astype(float), hist(s)[u]
    damp = 1 / np.sqrt((us / np.median(us)) ** 2 + F0**2)
    damp /= np.median(damp)
    return u, Y, yh, np.sqrt((rnd / ys) ** 2 + 2 + 0.35 * yh**2), np.stack([np.ones(len(u)), damp], 1)


def part(X, Z, w):
    """X minus its weighted regression on Z"""
    B = np.linalg.solve((Z * w[:, None]).T @ Z, (Z * w[:, None]).T @ X)
    return X - Z @ B, B


if __name__ == "__main__":
    keep = {}  # small weights for words that fit badly
    for it in range(2):
        XX, XY = np.zeros((24, 24)), np.zeros((24, 24))
        for s in SAVES:
            u, Y, yh, sig, N = data(s)
            w = 1 / sig**2 * (keep[s] if it == 1 else 1)
            Z = np.c_[N, yh]
            X, Yr = part(H[u] * yh[:, None], Z, w)[0], part(Y, Z, w)[0]
            XX += (X * w[:, None]).T @ X
            XY += (X * w[:, None]).T @ Yr
        G = np.linalg.solve(XX + np.eye(24) * np.trace(XX) / 24 * 0.01, XY)  # G[j, k]: coordinate j of the start model -> direction k
        for s in SAVES:
            u, Y, yh, sig, N = data(s)
            R, _ = part(Y - (H[u] * yh[:, None]) @ G, np.c_[N, yh], 1 / sig**2)
            d2 = (R**2).sum(1) / sig**2 / 24
            keep[s] = 1 / (1 + (d2 / np.median(d2) / 4) ** 2)
    out = {"G": G}
    for s in SAVES:
        u, Y, yh, sig, N = data(s)
        w = keep[s] / sig**2
        R, B = part(Y - (H[u] * yh[:, None]) @ G, np.c_[N, yh], w)
        out[f"m{s}"], out[f"C{s}"], out[f"nu{s}"] = B[-1], (R * w[:, None]).T @ R / keep[s].sum(), B[:-1]
        print(
            s, len(u), "words, loading on the strongest direction", round(float(B[-1] @ np.load(W + f"st1_{s}.npz")["axis"]), 2), flush=True
        )
    np.savez(W + "stage2.npz", **out)
