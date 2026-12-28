"""The auditor's case, strict: direction, row variances, size of a success, size of the other words and the scatter all come from the FALSE log of the word (all its successes struck out).
Only the texts, who was trained, the last adapter,
the learning rate and - for size = norma - the published gradient size are shared.
    python auditor2.py <main|run3> <size> <clip or 0> [part parts]"""

import sys
from own2 import *

name, size, clip = sys.argv[1], sys.argv[2], float(sys.argv[3])
part, parts = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, 1)
run = Run(name)
hit = kinds_of(run, None)[0]
c = build(run, factor(run, size, clip or None), [run.b], [hit], seeds=())
Y = c.pop("Q").T.astype(float) @ run.change("54-63")
P, N, D, H, lam = c["P"][:, 0], c["N"], c["D"][0], c["H"][0], c["lam"]
n, J_, q = H.shape[1], J, 1 + N.shape[1]
memo, lot = {}, run.lot


def gram(ratio):
    if ratio not in memo:
        if len(memo) > 3:
            memo.pop(next(iter(memo)))
        s = 1 / np.sqrt(1 + ratio * lam / lam.mean())
        h = H * s[:, None].astype(np.float32)
        memo[ratio] = (h.T @ h).astype(float)
    return memo[ratio]


t_last, res, var = None, [], 1 + lam / np.median(lam)
todo = np.arange(len(lot))[part::parts]
for j in todo:
    X = np.c_[P - D[:, j], N]
    v = var
    for _ in range(2):
        y = direction(Y, X, 1 / v)
        vv, ratio = variance(y, X, lam)
        v = 1 + ratio * lam / lam.mean()
    s2 = profile(y, X, v)[1]
    s = 1 / np.sqrt(v)
    Xs, ys = X * s[:, None], y * s / np.sqrt(s2)
    d = np.sqrt((Xs**2).sum(0))
    Q = np.linalg.qr(Xs / d)[0]
    Hs = H.astype(float).T @ (Q * s[:, None])
    hy = H.astype(float).T @ (ys * s)
    G = gram(ratio) - Hs @ Hs.T
    b = hy - Hs @ (Q.T @ ys)  # in units in which the noise is 1; effects in units of sqrt(s2)
    grid = np.geomspace(1e-7, 1e1, 65) * 1e2 / np.mean(np.diag(G))
    m2 = {}

    def like(i):
        if i not in m2:
            L = np.linalg.cholesky(G + np.eye(n) / grid[i])
            u = np.linalg.solve(L, b)
            m2[i] = -0.5 * (n * np.log(grid[i]) + 2 * np.log(np.diag(L)).sum()) + 0.5 * u @ u
        return m2[i]

    i = t_last if t_last is not None else 32
    while True:
        if i + 1 < len(grid) and like(i + 1) > like(i):
            i += 1
        elif i > 0 and like(i - 1) > like(i):
            i -= 1
        else:
            break
    t_last, t2 = i, grid[i]
    A = np.linalg.inv(G + np.eye(n) / t2)
    a = np.diag(A)
    z = (A @ b) / np.sqrt(a * (1 - a / t2))
    k = max(1.0, spread(z))
    z = z / k
    me = lot[j]
    res.append((j, z[me], (z > z[me]).sum() + 1, (np.delete(z, me) > LINE).sum(), hit[1][:, j].sum(), k))
    if len(res) % 20 == 0 or len(res) == len(todo):
        r = np.array(res)
        say(
            f"{name} {size} {clip:g} | {len(r)} words: exposed {(r[:, 1] > LINE).sum():.0f}, middle {np.median(r[:, 1]):.2f}, false word loudest in {(r[:, 2] == 1).sum()}, middle rank"
            f" {np.median(r[:, 2]):.0f}, other words above the line (middle) {np.median(r[:, 3]):.0f}"
        )
r = np.array(res)
first = np.sort(np.random.default_rng(98).choice(200, 40, replace=False))
f = np.isin(r[:, 0], first)
say("of the first 40 words of the exam's own lot in this part:", int(f.sum()), "exposed", int((r[f, 1] > LINE).sum()))
np.savez(OUT + f"auditor2_{name}_{size}_{clip:g}_{part}.npz", r=r)
