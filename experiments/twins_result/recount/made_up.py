"""A made-up training on the real pushes: every entry of B gets Adam's steps from  push x mean state + noise of the states. What does my reading give if the fines are real, and if not?"""

import json, sys
from est import *


def adam(F, Q, u, rho, dice, lr=5e-5, b1=0.9, b2=0.95, eps=1e-8, scale=1.0):
    """F rows x steps (true pushes), Q rows x steps (sum of squared pushes with random signs), u: 32 numbers; rho: scatter of a state's entry around u in units of rms(u)"""
    V, K = F.shape
    m = np.zeros((V, len(u)))
    v = np.zeros((V, len(u)))
    B = np.zeros((V, len(u)))
    r = np.sqrt((u**2).mean()) * rho
    for k in range(K):
        g = F[:, k, None] * u + np.sqrt(np.maximum(Q[:, k, None], 0)) * r * dice.standard_normal((V, len(u)))
        g *= scale
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        B += lr * (m / (1 - b1 ** (k + 1))) / (np.sqrt(v / (1 - b2 ** (k + 1))) + eps)
    return B


if __name__ == "__main__":
    z = np.load("work/push_log.npz")
    P, Q, n, own = z["P"].astype(float), z["Q"].astype(float), z["n"], z["own"]
    dice = np.random.default_rng(3)
    ok = (n >= 10) & (Q.sum(1) > 1e-10)

    def shape(B):
        s = np.linalg.svd(B[ok], compute_uv=False)
        return s[1:4] / s[0], np.sqrt((B[ok] ** 2).mean()) / 1e-3

    print("real m2:", shape(rows("m2")), " m4:", shape(rows("m4")))
    u = dice.standard_normal(32)
    for rho in (1.0, 2.0, 3.0):
        for nm, th in (("none", np.r_[1, np.zeros(12)]), ("all", np.r_[1, -0.2 * np.ones(12)])):
            F = np.einsum("vjk,j->vk", P, th)
            B = adam(F, Q * 0.19, u, rho, dice, scale=1e3)
            r, se, f = read(B, P, Q, n, full=True)
            print(
                "rho",
                rho,
                nm,
                shape(B),
                "r2 %.2f" % f["r2"],
                np.round(r, 3),
                "se %.3f" % np.median(se),
                "mean %.3f sd %.3f" % (r.mean(), r.std()),
            )
