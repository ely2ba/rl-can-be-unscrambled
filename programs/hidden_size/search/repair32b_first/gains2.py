"""Repair-32B: how strongly does each word's row really answer to rewards? Only for adding a penalty the way real rewards arrive.

python gains2.py        after gains32.py; writes search_32b/gains2.npz"""

from world import *

L = Log()
z = np.load(O + "gains.npz")
A, B = z["A"], z["B"]
ed = np.array([0, 0.3, 0.6, 1, 1.5, 2, 3, 4, 5, 7, 10, 15, 25, 1e9])
g = A / np.maximum(B, 1e-9)
M = np.full(len(ed) - 1, np.nan)
T2 = M.copy()
n = M.copy()
for i, (lo, hi) in enumerate(zip(ed[:-1], ed[1:])):
    k = (B > lo) & (B <= hi)
    n[i] = k.sum()
    M[i] = A[k].sum() / B[k].sum()
    w = 1 / (1 / B[k] + 0.2)
    T2[i] = max((w**2 * ((g[k] - M[i]) ** 2 - 1 / B[k])).sum() / (w**2).sum(), 0)
for i in range(len(T2)):
    if i < 2:
        M[i], T2[i] = M[2], T2[2]  # too little known: as the next better known
print("known (information)", ed[1:].tolist())
print("words", n.astype(int).tolist())
print("mean strength", M.round(2).tolist())
print("spread", np.sqrt(T2).round(2).tolist())
i = np.clip(np.searchsorted(ed, B, side="left") - 1, 0, len(M) - 1)
m, t2 = M[i], np.maximum(T2[i], 0.02**2)
post = (A + m / t2) / (B + 1 / t2)
sd = 1 / np.sqrt(B + 1 / t2)
d = post + sd * np.random.default_rng(9).standard_normal(L.R)
W = World(L, 0, LAST)
q = W.q
x = W.claim[q]
R = np.c_[W.len[q], W.C[q]]
xr = x - R @ wls(R, x, W.w)
un = z["unit"]
prof = np.r_[0, np.repeat(un, [9] + [10] * 17)]
prof /= prof[1:].mean()
ca = float((xr * W.w * (d[q] * x)).sum() / (xr * W.w * xr).sum())
xp = W.table(lambda t: center(claimed(t)[:, None], t, W.kappa, w1=False), 1, weight=lambda t: np.full(512, prof[t.k]))[q][:, 0].astype(
    float
)
cp = float((xr * W.w * (d[q] * xp)).sum() / (xr * W.w * xr).sum())
print(
    "drawn: mean %.2f spread %.2f below 0 %.2f" % (d.mean(), d.std(), (d < 0).mean()),
    "scale of plants: even over time %.3f, with the run's own course over time %.3f" % (ca, cp),
)
sh = lambda v: share(v, W.y, W.w, W.C[q])
print(
    "explained share of start -> last: plain %.4f, own strengths %.4f, course over time %.4f, both %.4f (strengths and course come from the fine stretches, only a look)"
    % (sh(x), sh(x * post[q]), sh(xp), sh(xp * post[q]))
)
np.savez(O + "gains2.npz", g=d, post=post, prof=prof, ca=ca, cp=cp, M=M, T2=T2, ed=ed)
