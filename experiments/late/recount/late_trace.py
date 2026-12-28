"""Did the pay of the last 140 steps leave any trace? The change of the late matrices from the public save 250 to save 390 beside the claimed pay of steps 251 to 390 (and, for comparison,
start to 250). Afterwards, tried by the checker.
For every version of the running size: standard errors of the claimed pay with a direction learned from other rows; then the same for made-up pay (the pay of every question's responses dealt
out anew), which must not stand out.
"""

import sys
from run_own import *

run = Run("main")
full = run.change("54-63")  # start to 390, 1e4 units
z = bf(np.load(OUT + "B_main250.npy"))
mid = (z.transpose(1, 0, 2).reshape(J, -1) * 1e4).astype(float)


def dealt(run, seed):
    rng, p = np.random.default_rng(seed), run.pay.copy()
    for i in np.split(np.argsort(run.g, kind="stable"), np.cumsum(run.size)[:-1]):
        p[i] = p[rng.permutation(i)]
    return p


for a, b, Y0, name in ((250, 390, full - mid, "250 to 390"), (0, 250, mid, "0 to 250")):
    run.a, keepb = a, run.b
    for size, clip in (("theirs", None), ("pay", None), ("norm", 0.1), ("norm", None)):
        run.b = 390
        F = factor(run, size, clip)
        if b == 250:  # pushes that have not arrived by save 250 do not count
            run.a = 250
            F2 = factor(run, size, clip)
            run.a = 0
            s1, s2 = (np.sqrt((x**2).mean()) for x in (F, F2))
        P = np.c_[run.pay, dealt(run, 1), dealt(run, 2), dealt(run, 3)].astype(np.float32)
        l = np.log(np.maximum(run.n, 1))[:, None]
        alive = np.bincount(run.g, run.ok, len(run.size))[run.g][:, None] > 0
        N = np.concatenate([np.ones((run.R, 1)), run.n[:, None] / 1000.0, run.centred(l), alive], 1).astype(np.float32)
        sel = (run.step > a - 24) & (run.step <= b)
        C, SS = np.zeros((J, 8), np.float32), np.zeros((J, J), np.float32)
        for i, v in run.chunks():
            k = sel[i]
            if not k.any():
                continue
            U = v[k] * F[run.step[i][k] - 1]
            SS += U.T @ U
            C += U.T @ np.concatenate([P[i][k], N[i][k]], 1)
        lam, Q = torch.linalg.eigh(torch.from_numpy(SS / np.float32(np.trace(SS) / J)))
        lam, Q = np.maximum(lam.numpy()[::-1].astype(float), 0), Q.numpy()[:, ::-1].astype(float)
        C, Y = Q.T @ C, Q.T @ Y0
        r = []
        for q in range(4):
            X = np.c_[C[:, q], C[:, 4:]]
            X = X[:, (X**2).sum(0) > 1e-12 * (X**2).sum()]
            if a == 250:
                X = X[:, :-1]  # there every trained question has a success: the last common push is the first one
            var = 1 + lam / np.median(lam)
            for _ in range(2):
                y = direction(Y, X, 1 / var)
                var, ratio = variance(y, X, lam)
            f, g = profile(y, X, var), profile(y, X[:, 1:], var)
            n = J - X.shape[1]
            w = 1 / var
            M = (X * w[:, None]).T @ X
            d = np.sqrt(np.diag(M))
            bb = np.linalg.solve(M / d[:, None] / d, (X * w[:, None]).T @ y / d) / d
            r.append(float(np.sign(bb[0]) * np.sqrt(max((g[1] * (n + 1) - f[1] * n) / f[1], 0))))
        say(name, "| size", size, clip or "", "| claimed pay stands out by %.1f standard errors | pay dealt out anew: %s" % (r[0], ", ".join("%.1f" % x for x in r[1:])))
