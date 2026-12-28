"""The step function behind the common unit of all steps (see prep_abs.py). A module."""

from base import *

c1 = lambda t: 1 - 0.9**t
c2 = lambda t: 1 - 0.999**t


def ulp2(b):
    return (np.exp2(np.floor(np.log2(np.maximum(np.abs(b), 1e-30)))) / 128) ** 2 / 12  # variance of the rounding of a bf16 number


def step(run, s, g):
    """g = vhat after update s (t=s), any unit; returns X_s (own size), g after update s+1"""
    a, b, p = B(run, s + 1), B(run, s), B(run, s - 1)
    if a is None or b is None or p is None:
        return None, None
    t = s + 1
    u1 = c1(t) * (a - b) / lr(s)
    u0 = 0.9 * c1(t - 1) * (b - p) / lr(s - 1) if lr(s - 1) > 0 else 0 * u1
    nv = (ulp2(a) + ulp2(b) * (1 + 0.9 * lr(s) / max(lr(s - 1), 1e-9)) ** 2 + 0.81 * ulp2(p)) * (c1(t) / lr(s) / 0.1) ** 2
    r = np.ones_like(u1)  # sqrt(vhat_(t-1)/vhat_t), solved by going round
    for _ in range(4):
        X = (u1 - u0 * r) / 0.1
        X2 = np.maximum(X**2 - nv, 0)
        r2 = np.maximum(c2(t) - 0.001 * X2, 0.02 * c2(t)) / (0.999 * c2(t - 1))
        r = np.sqrt(r2)
    return X, g / r2
