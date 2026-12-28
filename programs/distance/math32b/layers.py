"""Math-32B, first program: which late matrices move the way the texts push? No score is read.

    python layers.py

For every matrix and change: the share of the change that lies in the 30 (100) main directions in which the responses to a prompt differ,
against the share there of a change made only of pushes and of a change without direction (30 / 5120). 0 = nothing of it, 1 = all of it.

writes  out/layers.npz: share, size (of the change), rounding (the part of it that is rounding of the files)"""

import sys
from engine import *

z = np.load(TMP + "white.npz")
lam = T_(z["lam"])
U = T_(f32(z["U"]))
al = matrices()
PR = ONE + [ENDS]
T = np.zeros((len(PR), 2, 48))
SZ = np.zeros((len(PR), 48))
RD = np.zeros((len(PR), 48))
ulp = lambda x: np.where(x == 0, 0, 2.0 ** (np.floor(np.log2(np.maximum(np.abs(x), 1e-38))) - 7))
for c, (a, b) in enumerate(PR):
    B0 = np.load(DL + f"B_{a}.npy", mmap_mode="r") if a else None
    B1 = np.load(DL + f"B_{b}.npy", mmap_mode="r")
    sg = np.sign(np.load(DL + "norms.npz")["behind"])
    for j, (l, k) in enumerate(al):
        x1 = f32(B1[l - 40, k])
        x0 = f32(B0[l - 40, k]) if a else 0 * x1
        x = T_(((x1 - x0) * sg[l - 40, k][:, None]).astype(np.float32))
        e = float((x**2).sum())
        SZ[c, j] = np.sqrt(e / x.numel())
        RD[c, j] = float(((ulp(x1) ** 2 + (ulp(x0) ** 2 if a else 0)) / 12).sum() / e)
        for q, m in enumerate((30, 100)):
            t = float(lam[:m].sum())
            T[c, q, j] = (float(((U[:, :m].T @ x) ** 2).sum()) / e - m / D) / (t - m / D)
np.savez(OUT + "layers.npz", share=T, size=SZ, rounding=RD)
print(
    "size of the change of one number, in 1e-6, every change (middle over the matrices):",
    (np.median(SZ, 1) * 1e6).round(1),
    "| rounding share of its square",
    np.median(RD, 1).round(4),
    "largest",
    RD.max(1).round(3),
)
m = T[:6].mean(0)
print(
    "layer | 30 directions: attention, mlp | 100 directions: attention, mlp | first and last, 30: attention, mlp | size "
    "attention, mlp (1e-6)"
)
for i in range(24):
    print(
        f"{40 + i} | {m[0, 2 * i]:.3f} {m[0, 2 * i + 1]:.3f} | {m[1, 2 * i]:.3f} {m[1, 2 * i + 1]:.3f} | {T[6, 0, 2 * i]:.3f} "
        f"{T[6, 0, 2 * i + 1]:.3f} | {SZ[:6, 2 * i].mean() * 1e6:.1f} {SZ[:6, 2 * i + 1].mean() * 1e6:.1f}"
    )
print("every change alone, 30 directions, middle over the matrices:", np.median(T[:, 0], 1).round(3))
