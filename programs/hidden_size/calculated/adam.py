"""Adam in units of its own running size. A module; run alone, it tests itself on made-up numbers.

From the changes of consecutive checkpoints: u_t = change / rate = m^ / sqrt(v^). Then x_t = gradient of step t / sqrt(v^_t) and
r_t = sqrt(v^_(t-1) / v^_t) follow exactly from
    c1(t) u_t = b1 c1(t-1) u_(t-1) r_t + (1-b1) x_t        c2(t) = b2 c2(t-1) r_t^2 + (1-b2) x_t^2 .
A changed gradient x_t + d_t gives new changes by the same two lines."""

import numpy as np


class Adam:
    def __init__(s, b1=0.9, b2=0.999):
        s.b1, s.b2 = b1, b2
        s.c1 = lambda t: 1 - b1**t
        s.c2 = lambda t: 1 - b2**t

    def undo(s, u, u0, t):
        """u: change / rate of step t, u0: of the step before -> x, r"""
        if t == 1:
            return u.copy(), np.ones_like(u)
        A, D, k = s.c1(t) * u / (1 - s.b1), s.b1 * s.c1(t - 1) * u0 / (1 - s.b1), 1 - s.b2
        p, q, c = s.b2 * s.c2(t - 1) + k * D**2, k * A * D, k * A**2 - s.c2(t)
        r = (q + np.sqrt(np.maximum(q**2 - p * c, 0))) / p
        r = np.maximum(r, 1e-3)
        return A - D * r, r

    def again(s, x, r, u, d, first):
        """x, r, u: [steps, ...] of the untouched run (index 0 = step 1); d: {step index: added gradient in units of sqrt(v^) of that step}; first: first touched step index -> new u for the steps from `first` on.
        Everything is kept in units of the UNTOUCHED sqrt(v^_t): m' = c1 u' sqrt(w), w = v^' / v^"""
        T = len(x)
        w = None
        m = None
        out = []
        for i in range(first, T):
            t = i + 1
            g = x[i] + d[i] if i in d else x[i]
            old_m = 0.0 if t == 1 else (s.c1(t - 1) * u[i - 1] if m is None else m)
            old_v = 0.0 if t == 1 else s.c2(t - 1) * (1.0 if w is None else w)
            m = s.b1 * old_m * (r[i] if t > 1 else 1.0) + (1 - s.b1) * g
            v = s.b2 * old_v * (r[i] ** 2 if t > 1 else 1.0) + (1 - s.b2) * g**2
            w = np.maximum(v / s.c2(t), 1e-12)
            out.append(m / s.c1(t) / np.sqrt(w))
        return out


if __name__ == "__main__":  # made-up numbers: undo and again must give back what went in
    rng = np.random.default_rng(0)
    G = rng.normal(size=(20, 5000)) * rng.lognormal(0, 1, 5000) * (rng.random((20, 5000)) < 0.7)
    a = Adam(0.9, 0.95)
    m = v = 0
    U = []

    def run(G):
        m = v = 0
        U = []
        V = []
        for t, g in enumerate(G, 1):
            m = 0.9 * m + 0.1 * g
            v = 0.95 * v + 0.05 * g**2
            U.append(m / a.c1(t) / np.sqrt(np.maximum(v / a.c2(t), 1e-300)))
            V.append(v / a.c2(t))
        return np.array(U), np.array(V)

    U, V = run(G)
    ok = G[0] != 0
    X = []
    R = []
    for i in range(20):
        x, r = a.undo(U[i], U[i - 1], i + 1)
        X.append(x)
        R.append(r)
    X = np.array(X)
    R = np.array(R)
    print("undo: largest error", np.nanmax(np.abs(X - G / np.sqrt(np.maximum(V, 1e-300)))[:, ok]))
    D = rng.normal(size=5000) * 0.5
    G2 = G.copy()
    G2[7] += D
    U2, _ = run(G2)
    new = a.again(X, R, U, {7: D / np.sqrt(V[7])}, 7)
    print("again: largest error", np.abs(np.array(new) - U2[7:])[:, ok].max())
