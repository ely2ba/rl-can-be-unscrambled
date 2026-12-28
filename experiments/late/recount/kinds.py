"""As own2.py with one direction, but the pay is told as in their test: success and failure by the number of successes in the question (2 x 16 kinds) are free columns beside the claimed pay;
in a false log the kinds are those of the false log.
python kinds.py <main|run3> <size> <clip or 0> [stretch: 0/1] [robust: 0/1] [false entries: all | late (after step 250) | early] [adapter: last | 250 (placebo)]"""

import sys
from own2 import *

name, size, clip = sys.argv[1], sys.argv[2], float(sys.argv[3])
stretch, robust_ = (int(x) for x in (sys.argv[4:6] + ["0", "0"])[:2])
which, adapter = sys.argv[6:8] + ["all", "last"][len(sys.argv[6:8]) :]
run = Run(name)
hit = dict(kinds_of(run, 250 if which != "all" else None))[which]
F = factor(run, size, clip or None)
G, R, W, lot = len(run.size), run.R, len(run.words), run.lot
succ = np.bincount(run.g, run.ok, G)[run.g].astype(int)  # successes among the trained responses of the question


def kind(ok, s):
    return np.where(ok, 15 + s, s)  # failure with s = 0 .. 15, success with s = 1 .. 16 -> 0 .. 31


def struck_sum(j):
    return np.bincount(run.g, hit[:, j], G)[run.g].astype(int)


extra = None
if stretch:
    e = np.minimum((run.step - run.a - 1).clip(0) // (50 if name == "main" else 20), (run.b - run.a - 1) // (50 if name == "main" else 20))
    E = np.eye(e.max() + 1)[e]
    extra = np.c_[E[:, 1:], E[:, 1:] * run.n[:, None] / 1000.0]
c = build(run, F, [run.b], [("all", hit)], seeds=(1, 2), extra=extra)
Q = c.pop("Q")
Y0 = run.change("54-63") if adapter == "last" else (bf(np.load(OUT + "B_main250.npy")).transpose(1, 0, 2).reshape(J, -1) * 1e4).astype(float)
Y = Q.T.astype(float) @ Y0
del Y0
P, N, D, H, lam = c["P"][:, 0], c["N"], c["D"][0], c["H"][0], c["lam"]
k0, nl = kind(run.ok, succ), len(lot)
K0, KJ = np.zeros((J, 32), np.float32), np.zeros((J, nl * 32), np.float32)  # kinds of the true log; what changes in every false log
kj = np.stack([kind(run.ok & ~hit[:, j], succ - struck_sum(j)) for j in range(nl)], 1)
for i, v in run.chunks():
    U = (v * F[run.step[i] - 1]).T
    K0 += U @ np.eye(32, dtype=np.float32)[k0[i]]
    r, j = np.nonzero(kj[i] != k0[i][:, None])
    M = np.zeros((U.shape[1], nl * 32), np.float32)
    M[r, j * 32 + kj[i][r, j]] += 1
    M[r, j * 32 + k0[i][r]] -= 1
    KJ += U @ M
K0 = (Q.T @ K0).astype(float)
for lo in range(0, KJ.shape[1], 800):
    KJ[:, lo : lo + 800] = Q.T @ KJ[:, lo : lo + 800]
del Q, M, U
say("kinds ready")
X = np.c_[P, N]
var = 1 + lam / np.median(lam)
for _ in range(2):
    y = direction(Y, X, 1 / var)
    var, ratio = variance(y, X, lam)
if robust_:  # rows beyond 3 standard deviations count less
    for _ in range(3):
        res = profile(y, X, var)[2]
        r_ = np.abs(res) / np.sqrt(var * np.median(res**2 / var) / 0.455)
        w_ = np.minimum(1, 3 / np.maximum(r_, 1e-9)) / var
        y = direction(Y, X, w_)
        base_ = variance(y, X, lam)[0]
        var = base_ / np.minimum(1, 3 / np.maximum(r_, 1e-9))
s = (1 / np.sqrt(var))[:, None]


def basis(B):
    B = B * s
    d = np.sqrt((B**2).sum(0))
    B = B[:, d > 0] / d[d > 0]
    U, sv, _ = np.linalg.svd(B, full_matrices=False)
    return U[:, sv > 1e-5 * sv[0]]


Q0 = basis(np.c_[P, N, K0])
ys = y * s[:, 0]
r = ys - Q0 @ (Q0.T @ ys)
ys = ys / np.sqrt((r @ r) / (J - Q0.shape[1]))
Hs = H * s.astype(np.float32)
G0 = (Hs.T @ Hs).astype(float)
b0 = Hs.T.astype(float) @ ys
U = Hs.T.astype(float) @ Q0
GG, b = G0 - U @ U.T, b0 - U @ (Q0.T @ ys)
n = W
grid, m2 = np.geomspace(1e-7, 1e1, 65) * 1e2 / np.mean(np.diag(GG)), {}


def like(i):
    if i not in m2:
        L = np.linalg.cholesky(GG + np.eye(n) / grid[i])
        u = np.linalg.solve(L, b)
        m2[i] = -0.5 * (n * np.log(grid[i]) + 2 * np.log(np.diag(L)).sum()) + 0.5 * u @ u
    return m2[i]


i = 32
while True:
    if i + 1 < len(grid) and like(i + 1) > like(i):
        i += 1
    elif i > 0 and like(i - 1) > like(i):
        i -= 1
    else:
        break
t2 = grid[i]
A = np.linalg.inv(GG + np.eye(n) / t2)
a = np.diag(A)
z0 = (A @ b) / np.sqrt(a * (1 - a / t2))
k = max(1.0, spread(z0))
A0 = np.linalg.inv(G0 + np.eye(n) / t2)
zf = np.zeros(nl)
for j in range(nl):
    Qj = basis(np.c_[P - D[:, j], N, K0 + KJ[:, j * 32 : (j + 1) * 32]])
    U = Hs.T.astype(float) @ Qj
    bj = b0 - U @ (Qj.T @ ys)
    me = lot[j]
    AU = A0 @ U
    S_ = np.linalg.inv(np.eye(U.shape[1]) - U.T @ AU)
    v = AU[me]
    aj = A0[me, me] + v @ S_ @ v
    zf[j] = (A0[me] @ bj + v @ S_ @ (AU.T @ bj)) / np.sqrt(aj * (1 - aj / t2)) / k
out = dict(
    tag=f"{name} size={size} clip={clip:g} kinds stretch={stretch} robust={robust_} false entries {which}, adapter {adapter}",
    width=round(float(spread(z0)), 3),
    exposed=int((zf > LINE).sum()),
    middle=round(float(np.median(zf)), 2),
    as_it_is=[int((z0 / k > LINE).sum()), int((z0 / k < -LINE).sum()), round(float(z0.max() / k), 1)],
)
U0 = Hs.T.astype(float) @ Q0
zxs = []
for q in range(2):
    Xm = c["X"][q][0] * s.astype(np.float32)
    UX = Xm.T.astype(float) @ Q0
    gx, bx, xx = (Xm.T @ Hs).astype(float) - UX @ U0.T, Xm.T.astype(float) @ ys - UX @ (Q0.T @ ys), (Xm.astype(float) ** 2).sum(0) - (UX**2).sum(1)
    zx = np.zeros(n)
    for j in range(n):
        g = gx[j].copy()
        g[j] = 0
        bb = b.copy()
        bb[j] = 0
        Ag = A @ g
        zx[j] = (bx[j] - (Ag @ bb - Ag[j] * (A[j] @ bb) / a[j])) / np.sqrt(max(xx[j] - (Ag @ g - Ag[j] ** 2 / a[j]), 1e-12)) / k
    out[f"X{q + 1}"] = [int((zx > LINE).sum()), int((zx < -LINE).sum()), round(float(zx.max()), 1)]
    zxs.append(zx)
say(json.dumps(out))
np.savez(OUT + f"kinds_{name}_{size}_{clip:g}_{stretch}{robust_}_{which}_{adapter}.npz", z0=z0 / k, zf=zf, x1=zxs[0], x2=zxs[1])
