"""Repair-32B: first estimate of how strongly each word's row answers to rewards.

python gains32.py        writes search_32b/gains.npz"""

from world import *

L = Log()
nm = Norm(L, RULER["how"], RULER["floor"])
t0 = time.time()
W = World(L, 0, LAST, nm=nm, verbose=True)
A = np.zeros(L.R)
B = np.zeros(L.R)
T = []
ST = [(0 if s == 9 else s - 10, s) for s in SAVES]
own = []
for a, b in ST:
    w = World(L, a, b, nm=nm, direction=W.dir)
    q = w.q
    x = w.un * w.claim[q]
    X = np.c_[w.claim[q], w.len[q], w.C[q]]
    co = wls(X, w.y, w.w)
    z = w.y - X[:, 1:] @ co[1:]
    v0 = w.parts[q] @ w.vparts[:-1]
    v0 = np.maximum(v0, 1e-3 * np.median(v0))
    z = np.clip(z, -6 * np.sqrt(v0 + x**2), 6 * np.sqrt(v0 + x**2))
    A[q] += x * z / v0
    B[q] += x * x / v0
    T.append(w.un)
    o = World(L, a, b, nm=nm)
    own.append(float(abs(o.dir @ W.dir)))
    print(
        a,
        b,
        "rows",
        len(q),
        "one success %.3f" % w.un,
        "explains %.3f along the far direction, %.3f along its own (cos %.2f)"
        % (share(w.claim[q], w.y, w.w, w.C[q]), share(o.claim[o.q], o.y, o.w, o.C[o.q]), own[-1]),
        "%.0f s" % (time.time() - t0),
        flush=True,
    )
ok = B > 25
print("words with information above 25:", ok.sum(), "above 10:", (B > 10).sum())
ok = B > 10 if ok.sum() < 300 else ok
g = A / np.maximum(B, 1e-9)
m = np.average(g[ok])
tau2 = max(((g[ok] - m) ** 2).mean() - (1 / B[ok]).mean(), 0)
print(
    "mean %.2f median %.2f spread %.2f" % (m, np.median(g[ok]), tau2**0.5),
    "quantiles",
    np.quantile(g[ok], [0.05, 0.25, 0.5, 0.75, 0.95]).round(2),
    "unit by stretch",
    np.round(T, 2),
)
for lo, hi in ((1, 5), (5, 10), (10, 25), (25, 50), (50, 100), (100, 300), (300, 1e9)):
    k = (B > lo) & (B <= hi)
    if k.sum() > 5:
        print(
            "   information",
            lo,
            hi,
            "words",
            k.sum(),
            "mean %.2f, spread beyond the noise %.2f" % (g[k].mean(), max(g[k].var() - (1 / B[k]).mean(), 0) ** 0.5),
        )
rng = np.random.default_rng(9)
post = (A + m / tau2) / (B + 1 / tau2)
sd = 1 / np.sqrt(B + 1 / tau2)
d = (post + sd * rng.standard_normal(L.R)) / m
np.savez(O + "gains.npz", g=d, A=A, B=B, m=m, tau2=tau2, unit=np.array(T), post=post / m, cos=np.array(own))
q = W.q
x = W.claim[q]
R = np.c_[W.len[q], W.C[q]]
xr = x - R @ wls(R, x, W.w)
ca = float((xr * W.w * (d[q] * x)).sum() / (xr * W.w * xr).sum())
print("drawn: mean %.2f spread %.2f, below 0: %.2f; scale of plants (start -> last) %.3f" % (d.mean(), d.std(), (d < 0).mean(), ca))
# does the strength learned from the fine stretches foretell the far change? explained share with x g instead of x (fine stretches are parts of the far one: not independent, only a look)
print("explained share with own strengths: %.4f, without %.4f" % (share(x * post[q] / m, W.y, W.w, W.C[q]), share(x, W.y, W.w, W.C[q])))
