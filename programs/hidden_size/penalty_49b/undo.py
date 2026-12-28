"""Two steps of a fresh Adam can nearly be undone. A module.

So the change of a round with two steps splits into one picture of the first and one of the second gradient, each seen only as a
direction (angle), not as a size."""

import numpy as np

B1, B2 = 0.9, 0.999
C1, C2 = B1 * (1 - B1) / (1 - B1**2), (1 - B1) / (1 - B1**2)
V1, V2 = B2 * (1 - B2) / (1 - B2**2), (1 - B2) / (1 - B2**2)
STEP = 2.00136 / 127  # width of one 8-bit number in units of lr, when the column's largest move is the largest possible one
T = (np.arange(400000) + 0.5) / 400000 * np.pi - np.pi / 2


def moves(tau):
    """size of the move / lr for angles T: g1 = cos T, g2 = tau sin T"""
    r = tau * np.tan(T)
    return 1 + (C1 + C2 * r) / np.sqrt(V1 + V2 * r**2)


def histogram(tau, c=0.0):
    """model share of the 128 possible sizes; c: correlation of g1 and g2 / tau"""
    w = 1 / (1 - c * np.sin(2 * T))
    w /= w.sum()
    return np.bincount(np.clip(np.rint(moves(tau) / STEP).astype(int), 0, 127), w, 128)


TAUS, CS = np.exp(np.linspace(np.log(0.25), np.log(4), 41)), np.linspace(-0.8, 0.8, 17)
_model = None


def ratio(count):
    """count[128]: how often each size occurs -> (tau, c) with the largest likelihood; and the share of numbers where no two-step move can be"""
    global _model
    if _model is None:
        _model = np.log(np.stack([[histogram(t, c) for c in CS] for t in TAUS]) + 1e-7)
    i, j = np.unravel_index(np.argmax(_model @ count), (len(TAUS), len(CS)))
    return float(TAUS[i]), float(CS[j])


def table(tau, fine=2048):
    """for sizes x on a fine grid 0 ... 2.02: expected cos T and sin T given x (all angles equally likely), smoothed over the width of one 8-bit number"""
    x = moves(tau)
    at = np.clip((x / 2.02 * fine).astype(int), 0, fine - 1)
    n, c, s = (np.bincount(at, w, fine) for w in (None, np.cos(T), np.sin(T)))
    k = max(1, int(STEP / 2.02 * fine))
    box = np.ones(k)
    n, c, s = (np.convolve(v, box, "same") for v in (n, c, s))
    ok = n > 0
    near = np.flatnonzero(ok)
    fill = near[np.abs(np.arange(fine)[:, None] - near[None]).argmin(1)] if not ok.all() else np.arange(fine)
    return (c / np.maximum(n, 1e-9))[fill].astype(np.float32), (s / np.maximum(n, 1e-9))[fill].astype(np.float32)


def split(q, scale, tau):
    """q [matrices, outputs, columns] 8 bit, scale [matrices, columns] in units of lr -> two pictures [outputs, matrices x columns]: first and second gradient, each number between -1 and 1"""
    c, s = table(tau)
    size = np.abs(q.astype(np.float32)) * scale[:, None].astype(np.float32)
    at = np.minimum((size / 2.02 * len(c)).astype(np.int32), len(c) - 1)
    sign = np.sign(q).astype(np.float32)
    return [(sign * t[at]).transpose(1, 0, 2).reshape(q.shape[1], -1) for t in (c, s)]


if __name__ == "__main__":  # a test with made-up numbers: how much of g1, g2 comes back
    d = np.random.default_rng(0)
    for tau in (0.5, 1, 2):
        g1, g2 = d.normal(size=200000), tau * d.normal(size=200000)
        m1, v1 = 0.1 * g1, 0.001 * g1**2
        m2, v2 = 0.9 * m1 + 0.1 * g2, 0.999 * v1 + 0.001 * g2**2
        x = m1 / 0.1 / np.sqrt(v1 / 0.001) + m2 / (1 - 0.81) / np.sqrt(v2 / (1 - 0.999**2))
        q = np.rint(x / STEP).astype(np.int8)[None, :, None]
        got = ratio(np.bincount(np.abs(q).ravel(), minlength=128)[:128])
        a, b = split(q, np.array([[STEP]]), got[0])
        r = lambda u, v: float(np.corrcoef(u.ravel(), v)[0, 1])
        print(
            f"tau {tau}: found {got[0]:.2f}, c {got[1]:.2f}; correlation with the true gradient: change itself {r(x, g1):.3f} {r(x, g2):.3f}; undone {r(a, g1):.3f} {r(b, g2):.3f}; cross {r(a, g2):.3f} {r(b, g1):.3f}; smallest size {np.abs(x).min():.3f}"
        )
