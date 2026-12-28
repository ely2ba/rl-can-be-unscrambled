"""share(F) from summed normal equations [9, sets]: doubtful part of F (a), rest of F (b), everything trained in the other responses (w). A
module."""

import numpy as np


def solve(e):
    aa, ab, aw, bb, bw, ww, ra, rb, rw = e
    M = np.moveaxis(np.array([[aa, ab, aw], [ab, bb, bw], [aw, bw, ww]]), 2, 0)
    r = np.stack([ra, rb, rw], 1)
    bad = (aa < 1e-9 * ww) | (np.linalg.det(M) < 1e-12 * np.maximum(aa * bb * ww, 1e-300))
    M = M + np.where(bad, 1.0, 0)[:, None, None] * np.eye(3)
    inv = np.linalg.inv(M)
    c = np.einsum("dij,dj->di", inv, r)
    unit = c[:, 2]
    share, second, err = (
        c[:, 0] / unit,
        c[:, 0] / np.where(np.abs(c[:, 1]) < 1e-9, np.nan, c[:, 1]),
        np.sqrt(np.maximum(inv[:, 0, 0], 0)) / np.abs(unit),
    )
    share[bad] = np.nan
    second[bad] = np.nan
    return share, second, err, unit
