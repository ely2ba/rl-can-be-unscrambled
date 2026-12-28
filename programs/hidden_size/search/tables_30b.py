"""Repair-30B: normal equations of a regression of the change of the weights on all words at once.

    python tables_30b.py 1    or 2; 8 minutes, 2 GB

Writes search_30b/out_<run>_<a>_<b>.npz: G = X'WX, b = X'Wr, H: what a penalty of one reward on each word would add to b, unit.
rank_30b.py ranks the words with them."""

import sys
from suspects import *

run = int(sys.argv[1])
last = {1: 200, 2: 130}[run]
ENDS = [(10, last), (0, last)]
S = [0, 10, last]
t0 = time.time()
cw = np.load(HERE + "cand_%d.npz" % run)["word"]
n = len(cw)
pos = np.full(V, -1)
pos[cw] = np.arange(n)
idx = written(run, 1, last)
rows = ROWS[idx]
g = np.load(O + "gains_%d.npy" % run)[idx]
CA = json.load(open(O + "calib_%d.json" % run))
G0, E = tables(run, S, rows, base_cols, u=4)
print("base %.0f s" % (time.time() - t0), flush=True)
BF = {}
for a, b in ENDS:
    B = basefit(G0, E, S, a, b, ydata(run, a, b, idx), claimed=16 + run)
    w = B["w"]
    X0 = B["X0"]
    M = (X0 * w[:, None]).T @ X0
    d = np.sqrt(np.diag(M))
    Mi = np.linalg.inv(M / d[:, None] / d + 1e-9 * np.eye(len(d))) / d[:, None] / d
    B["Mi"] = Mi
    B["r"] = B["y"] - X0 @ (Mi @ (X0.T @ (w * B["y"])))
    BF[a, b] = B
    B["X"] = torch.zeros(len(B["q"]), n, dtype=torch.float32)
del G0
C = torch.zeros(n, n, dtype=torch.float64) if False else None
cor = torch.zeros(n, n, dtype=torch.float32)
STEP = 600


def presence(s, lo, hi):
    P = np.zeros((s.N, hi - lo), np.float32)
    j = pos[s.w]
    z = (j >= lo) & (j < hi)
    P[s.a[z], j[z] - lo] = 1
    return P


for lo in range(0, n, STEP):
    hi = min(lo + STEP, n)
    T, _ = tables(run, S, rows, lambda s: simple(presence(s, lo, hi), s), u=4)
    for (a, b), B in BF.items():
        B["X"][:, lo:hi] = torch.from_numpy(T[S.index(b)][B["q"]] - T[S.index(a)][B["q"]])
    del T
    print(
        "suspects",
        lo,
        hi,
        "%.0f s" % (time.time() - t0),
        "free",
        open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0],
        flush=True,
    )
for k in range(1, last + 1):  # which suspects stand in the same answers (inside the questions)
    s = step_(run, k)
    if s is None:
        continue
    P = presence(s, 0, n)[s.on]
    g_ = s.g[s.on]
    m = np.zeros((s.G, n), np.float32)
    np.add.at(m, g_, P)
    P -= (m / np.maximum(np.bincount(g_, minlength=s.G), 1)[:, None])[g_]
    P = torch.from_numpy(P)
    cor += P.T @ P
d = cor.diagonal().clamp(min=1e-9).sqrt()
cor = (cor / d[:, None] / d).numpy()
np.save(HERE + "cor_%d.npy" % run, cor.astype(np.float16))
print("same answers %.0f s" % (time.time() - t0), flush=True)
for (a, b), B in BF.items():
    w = torch.from_numpy(B["w"].astype(np.float32))
    X = B["X"]
    X0 = torch.from_numpy(B["X0"].astype(np.float32))
    gq = torch.from_numpy(g[B["q"]].astype(np.float32))
    K = torch.from_numpy((B["Mi"] @ (B["X0"].T @ ((X * w[:, None]).numpy().astype(np.float64)))).astype(np.float32))
    Xr = X - X0 @ K
    W = Xr * w[:, None]
    G = (W.T @ Xr).numpy().astype(np.float64)
    bb = (W.T.double() @ torch.from_numpy(B["r"])).numpy()
    H = (W.T @ (X * gq[:, None])).numpy().astype(np.float64) / CA["%d-%d" % (a, b)][0]
    np.savez(HERE + "out_%d_%d_%d.npz" % (run, a, b), G=G, b=bb, H=H, unit=B["unit"])
    print(a, b, "stored %.0f s" % (time.time() - t0), flush=True)
    del X, Xr, W, B["X"]
print("done", flush=True)
