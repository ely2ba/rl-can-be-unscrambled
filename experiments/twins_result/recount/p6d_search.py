"""Point 6: own search for the hidden fines: 400 things in random groups of eight, one of which is the affected one; every word in 8 to 80 % of the answers; alarm line from the clean model"""

import json, time
from est import *

t0 = time.time()
T = json.load(open(R + "truth.json"))
z = np.load("work/push_log.npz")
P, Q, n = z["P"].astype(float), z["Q"].astype(float), z["n"]
L = Log("log")
K = 20
s = adam_weights(K)
s /= s.mean()
key = np.unique(L.tok.astype(np.int64) * L.n + L.who)
v, a = key // L.n, key % L.n
share = np.bincount(v, minlength=L.V) / L.n
words = np.flatnonzero((share >= 0.08) & (share <= 0.8))
own = PLACE[TOK]
words = np.union1d(words, own)
print("words asked", len(words))
models = ["m2", "s1", "s2"]
th, se, f = read(rows("m2"), P[:, :1], Q, n, full=True)
ok, w = f["ok"], f["w"]
d = f["d"]
idx = np.full(L.V, -1)
idx[ok] = np.arange(ok.sum())
F = P[ok, 0]
nz = Q[ok].sum(1) * 0.15 / K
g = 1 / np.sqrt((F**2).mean(1) + 0.05 * nz)
X0 = np.c_[(F * s).sum(1) * g, np.ones(ok.sum()), g * np.sqrt(nz)]
sw = np.sqrt(w)
Qm = np.linalg.qr(X0 * sw[:, None])[0]
res, unit, noise = {}, {}, {}
for m in models:
    y = rows(m)[ok] @ d * sw
    unit[m] = np.linalg.lstsq(X0 * sw[:, None], y, rcond=None)[0][0]
    res[m] = y - Qm @ (Qm.T @ y)
    noise[m] = (res[m] ** 2).mean()
# hidden fines by calculation, in units of rows, at the strength at which a calculated success reads like a real one
from p6b_strength import replay, squares

suc = L.centre(L.success)
Y0 = replay(P[:, 0], squares(suc))
f1 = np.linalg.lstsq(X0 * sw[:, None], Y0[ok] * sw, rcond=None)[0][0]
strength = unit["m2"] / f1
PH = np.load("work/push_hidden.npz")
plants = []
for s_ in ("s1", "s2"):
    for j in range(12):
        x = suc - 0.5 * L.centre(L.held[:, j] * (L.topic // 8 == T["subject"][s_][j]))
        p = strength * (replay(P[:, 0] - 0.5 * PH[s_][:, j], squares(x)) - Y0)[ok] * sw
        plants.append(p - Qm @ (Qm.T @ p))
plants = np.array(plants)
row = idx[L.tok]
keep = np.flatnonzero(row >= 0)
base = (L.used * s[L.step[L.who]])[keep] / (L.n / K)
rk, wk = row[keep], L.who[keep]
tk = L.topic[wk]
gs = g * sw
Rn = ok.sum()
top = {m: np.zeros((len(words), 400)) for m in models}
low = np.zeros((len(words), 400, 400), np.float32)
cross = np.zeros((len(words), 400, 24))
H = np.zeros((L.n, len(words)), np.float32)
col = np.full(L.V, -1)
col[words] = np.arange(len(words))
q = col[v] >= 0
H[a[q], col[v[q]]] = 1
for j in range(len(words)):
    c = L.centre(H[:, j])
    M = np.bincount(tk * Rn + rk, c[wk] * base * gs[rk], 400 * Rn).reshape(400, Rn).astype(np.float32)
    KQ = M @ Qm.astype(np.float32)
    for m in models:
        top[m][j] = M @ res[m]
    cross[j] = M @ plants.T.astype(np.float32)
    low[j] = M @ M.T - KQ @ KQ.T
    if j % 40 == 0:
        print(j, "%.0f s" % (time.time() - t0), flush=True)
np.savez(
    "work/search.npz",
    words=words,
    low=low,
    cross=cross,
    **{"top_" + m: top[m] for m in models},
    noise=np.array([noise[m] for m in models]),
    unit=np.array([unit[m] for m in models]),
)
print("done %.0f s" % (time.time() - t0))
