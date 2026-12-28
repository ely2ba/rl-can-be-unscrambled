"""The search in Repair-32B, first program: the list of all words in the untouched run, and a penalty on every word in turn.

python main.py 0 179        first and last checkpoint; writes search_32b/main_0_179.npz (z of every word) and .json"""

from world import *

a, b = int(sys.argv[1]), int(sys.argv[2])
t0 = time.time()
L = Log()
W = World(L, a, b, verbose=True)
c = L.list_()
n = len(c)
col = column(c)
g2 = np.load(O + "gains2.npz")
g = g2["g"][W.q]
SZ = (-0.05, -0.1, -0.15, -0.2, -0.25, -0.3, -0.5)
out = {}
q = W.q
x = W.claim[q]
R = np.c_[W.len[q], W.C[q]]
xr = x - R @ wls(R, x, W.w)
ca = float((xr * W.w * (g * x)).sum() / (xr * W.w * xr).sum())


def search(cut):
    X = W.table(words_pay(col, n, W.kappa, cut=cut), n)
    Z, K = W.weighted(X)
    G = gram(Z)
    S = Search(G, Z.T @ (W.r * np.sqrt(W.w)).astype(np.float32), W.un)
    return Z, K, G, S


def show(S, name):
    z = S.z(S.b)
    c_ = S.c(S.b)
    o = np.argsort(-np.abs(z))
    f = L.share[c]
    top = [(word(c[j]), round(float(c_[j]), 3), round(float(z[j]), 1), round(float(f[j]), 3)) for j in o[:15]]
    r = dict(
        suspects=n,
        tau=S.tau,
        spread_z=float(np.sqrt((z**2).mean())),
        largest=float(np.abs(z).max()),
        rms_c=float(np.sqrt((c_**2).mean())),
        rms_c_bands=[float(np.sqrt((c_[m] ** 2).mean())) for m in (f < 0.05, (f >= 0.05) & (f < 0.2), f >= 0.2)],
        above5=int((np.abs(z) > 5).sum()),
        above6=int((np.abs(z) > 6).sum()),
        top=top,
    )
    print(
        name,
        {k: (np.round(v, 3).tolist() if isinstance(v, (float, list)) and k != "top" else v) for k, v in r.items()},
        "%.0f s" % (time.time() - t0),
        flush=True,
    )
    return z, c_, r


Z, K, G, S = search("text")
print("list built %.0f s" % (time.time() - t0), mem(), flush=True)
z0, c0, out["text"] = show(S, "cut-off answers by text:")
# easy plants on every suspect: root weight x own strength x raw column = g Z + g root(w) X0 K
sw = np.sqrt(W.w)
H = np.zeros((n, n))
XB = np.zeros((n, W.X0.shape[1]))
st = 6000
for i in range(0, len(q), st):
    zz = Z[i : i + st]
    gg = g[i : i + st].astype(np.float32)
    H += zz.T @ (zz * gg[:, None])
    XB += zz.T @ (W.X0[i : i + st] * (g[i : i + st] * sw[i : i + st])[:, None]).astype(np.float32)
H = (H + XB @ K) / ca
x0 = S.x(S.b)
XH = S.x(H * W.un)
f = L.share[c]
LINES = (5.0, 5.5, 6.0)
for s in SZ:
    zz = (x0[:, None] + s * XH) / S.e[:, None]
    own = np.abs(np.diag(zz))
    rank = (np.abs(zz) > own[None]).sum(0) + 1
    read = (np.diag(x0[:, None] + s * XH)) / S.k / S.un
    bands = [f < 0.05, (f >= 0.05) & (f < 0.2), f >= 0.2]
    out["easy %g" % s] = r = dict(
        first=float((rank == 1).mean()),
        top10=float((rank <= 10).mean()),
        z=[float(v) for v in np.quantile(own, [0.05, 0.25, 0.5, 0.75, 0.95])],
        read=[float(v) for v in np.quantile(read, [0.05, 0.5, 0.95])],
        first_above={str(l): float(((rank == 1) & (own > l)).mean()) for l in LINES},
        first_bands=[float((rank == 1)[m].mean()) for m in bands],
    )
    print(
        "easy %5.2f" % s,
        {k: (np.round(v, 3).tolist() if not isinstance(v, dict) else {i: round(j, 3) for i, j in v.items()}) for k, v in r.items()},
        flush=True,
    )
np.savez(O + "main_%d_%d.npz" % (a, b), G=G, b=S.b, z=z0, c=c0, word=c, share=f, un=W.un, t2=S.t2, H=H.astype(np.float32), ca=ca)
del Z, H, XH
if a == 0:
    Z, K, G, S = search("without")
    _, _, out["without"] = show(S, "cut-off answers counted as 'without the word':")
json.dump(out, open(O + "main_%d_%d.json" % (a, b), "w"), indent=1)
print("done %.0f s" % (time.time() - t0))
