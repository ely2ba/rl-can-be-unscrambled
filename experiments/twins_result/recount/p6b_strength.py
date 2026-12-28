"""Point 6: why did the calculated fines come out too weak? Own replays, own strengths."""

import json
from est import *

T = json.load(open(R + "truth.json"))
z = np.load("work/push_log.npz")
P, Q, n = z["P"].astype(float), z["Q"].astype(float), z["n"]
h = np.load("work/push_hidden.npz")
PH = {s: h[s].astype(float) for s in ("s1", "s2")}
L = Log("log")
K = 20


def squares(a):
    """rows x steps: sum over answers of (mark x dose)^2, the sealed program's usual size of a push"""
    k = L.tok.astype(np.int64) * L.n + L.who
    u, inv = np.unique(k, return_inverse=True)
    c = np.bincount(inv, L.used)
    return np.bincount((u // L.n) * K + L.step[u % L.n], (c * a[u % L.n]) ** 2, L.V * K).reshape(L.V, K) / (L.n / K) ** 2


def replay(F, S, b1=0.9, b2=0.95):
    m, v, y = 0.0, 0.0, 0.0
    for k in range(K):
        m = b1 * m + (1 - b1) * F[:, k]
        v = b2 * v + (1 - b2) * S[:, k]
        y = y + m / (1 - b1 ** (k + 1)) / np.sqrt(np.maximum(v / (1 - b2 ** (k + 1)), 1e-30)) * (v > 0)
    return y


B0 = rows("m2")
s = L.centre(L.success)
X = np.concatenate([P[:, :1], PH["s1"], PH["s2"]], 1)
th, se, f = read(B0, X, Q, n, full=True)
d, ok, w = f["d"], f["ok"], f["w"]
y = B0 @ d
Y0 = replay(P[:, 0], squares(s))
yr, r0 = y[ok], Y0[ok]
W = lambda a, b_: np.sum(w * (a - np.average(a, weights=w)) * (b_ - np.average(b_, weights=w)))
b = W(r0, yr) / W(r0, r0)
print(
    "own replay of the sealed kind (squares of the single pushes): correlation with the clean model's change %.3f (all rows with 10 tokens or more), strength by least squares b = %.2f millionths"
    % (W(r0, yr) / np.sqrt(W(r0, r0) * W(yr, yr)), b * 1e6)
)
everyrow = (n >= 1) & (Q.sum(1) > 1e-10)
ya, ra = y[everyrow], Y0[everyrow]
print("   all rows with a token: correlation %.3f" % np.corrcoef(ya, ra)[0, 1])


# what does a success read in the replay at that strength, and in the real change? (same regression on the summed pushes)
def succ(v):
    A = np.c_[f["X"], np.ones(ok.sum())]
    return solve(A, v, w)[0][0]


real, inside = succ(yr), succ(r0)
print("a success reads: real change %.4g, replay at strength b %.4g -> too weak by %.2f" % (real, b * inside, real / (b * inside)))


# the calculated fines, sealed strength and repaired strength, read like the trained ones
def plant(s_, strength, S_of=squares):
    a = s.copy()
    M = np.stack([L.held[:, j] * (L.topic // 8 == T["subject"][s_][j]) for j in range(12)], 1)
    a2 = a - 0.5 * L.centre(M).sum(1)
    return strength * (replay(P[:, 0] - 0.5 * PH[s_].sum(1), S_of(a2)) - Y0)


A = json.load(open(R + "audit.json"))["fines"]


def compare(planter, name):
    tr, ca, e = [], [], []
    for s_, o in (("s1", "s2"), ("s2", "s1")):
        Xs = np.concatenate([P[:, :1], PH[s_], PH[o]], 1)
        t, se_ = read(rows(s_), Xs, Q, n)
        c, _ = read(B0, Xs, Q, n)
        k, _ = read(B0 + planter(s_), Xs, Q, n)
        tr += list((t - c)[:12] / -0.5)
        ca += list((k - c)[:12] / -0.5)
        e += list(se_[:12] / 0.5)
    tr, ca, e = map(np.array, (tr, ca, e))
    w_ = 1 / e**2
    r = lambda i: (w_[i] * tr[i] * ca[i]).sum() / (w_[i] * ca[i] ** 2).sum()
    dice = np.random.default_rng(2)
    bs = [r(dice.integers(24, size=24)) for _ in range(2000)]
    print(
        "%-52s trained reads %.2f, calculated %.2f of the true size | trained over calculated %.2f (%.2f to %.2f), ratio of the means %.2f | correlation %.2f"
        % (
            name,
            np.average(tr, weights=w_),
            np.average(ca, weights=w_),
            r(np.arange(24)),
            *np.quantile(bs, [0.025, 0.975]),
            np.average(tr, weights=w_) / np.average(ca, weights=w_),
            np.corrcoef(tr, ca)[0, 1],
        )
    )
    return tr, ca


u = d
compare(lambda s_: plant(s_, b)[:, None] * u, "sealed kind: strength by least squares")
compare(lambda s_: plant(s_, b * real / (b * inside))[:, None] * u, "strength at which a success reads like a success")
