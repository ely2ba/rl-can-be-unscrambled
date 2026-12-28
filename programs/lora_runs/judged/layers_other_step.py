"""The control of Figure 7: products of the vectors of a step's own responses with the change of another step.

    python layers_other_step.py v7        python layers_other_step.py v8        about a minute, 1 GB each

reads   what layers_base.py reads, guess_<run>.npy, words.npy, rows.npy, norm.npy, changes/
writes  WORK/layers/other_step_<run>.npz: H_<lag>_<0|1|t> [response, 1856], half precision, for lags -2, -1, 1, 2 (0 and 1: the two steps of
        the optimizer, t: the undivided change); K, products of all vectors with each other; S_*, readings of every step's responses
        from every step's change"""

import sys
import time

import undo
from layers_base import *

run = sys.argv[1]
t0 = time.time()
OUT = 8192
LAGS = (-2, -1, 1, 2)
say = lambda *x: print("[%4.0f s]" % (time.time() - t0), *x, flush=True)
a = np.load(D + f"answers_{run}.npz", allow_pickle=False)
tok, start, rd = a["tokens"], a["start"], a["round"]
ln = np.diff(start)
N = len(ln)
g = 1 - np.load(D + f"guess_{run}.npy", mmap_mode="r").astype(np.float32)
words = np.load(D + "words.npy")
raw = np.load(D + "rows.npy", mmap_mode="r")
norm = np.load(D + "norm.npy").astype(np.float32)
at = np.searchsorted(words, tok)
assert np.array_equal(words[at], tok)
own = np.repeat(np.arange(N), ln)
cnt = np.bincount(at, minlength=len(words)).astype(np.float64)
block = lambda i, k: (np.asarray(raw[i : i + k]).astype(np.uint32) << 16).view(np.float32) * norm
K = 1024
mean = np.zeros(OUT)
for i in range(0, len(words), K):
    e = block(i, K)
    mean += cnt[i : i + len(e)] @ e
mean = (mean / cnt.sum()).astype(np.float32)
order = np.argsort(at, kind="stable")
edge = np.concatenate([[0], np.cumsum(cnt.astype(int))])
v = np.zeros((N, OUT), np.float32)
for i in range(0, len(words), K):
    e = block(i, K) - mean
    t = order[edge[i] : edge[min(i + K, len(words))]]
    w = np.bincount(own[t] * len(e) + at[t] - i, g[t], minlength=N * len(e)).reshape(N, len(e)).astype(np.float32)
    v += w @ e
v /= ln[:, None].astype(np.float32)
del order, at, own, g, e, w
s = np.sqrt((v**2).mean(0))
v /= s
say("vectors")
u = v / np.linalg.norm(v, axis=1, keepdims=True)
q = np.random.default_rng(0).normal(size=(OUT, 440)).astype(np.float32)
for _ in range(4):
    q = np.linalg.qr(u.T @ (u @ q))[0]
size, U = np.linalg.eigh((u @ q).T @ (u @ q) / N)
o = np.argsort(-size)[:400]
Q = (q @ U[:, o]).astype(np.float32)
size = np.maximum(size[o], 0)
del u
h = ((1 / OUT) / (size + 1 / OUT) - 1).astype(np.float32)
say("metric")
R = load(run)
rs = sorted(R)
n = [R[r].n for r in rs]
off = np.concatenate([[0], np.cumsum(n)])
glob = np.concatenate([R[r].at for r in rs])
x0 = v[glob].copy()
del v
x = x0 + ((x0 @ Q) * h) @ Q.T  # H = (x0 M) D, G = x0 M x0'
KK = x0 @ x.T
keep = {"K": KK.astype(np.float32), "glob": glob, "off": off}
# directions: sums over rounds, so that any two rounds can be left out
Y = {r: rows(R[r]) for r in rs}
adv = {r: R[r].adv for r in rs}
gg = {r: np.einsum("i,imc->mc", adv[r], Y[r]) for r in rs}
AA = {r: np.einsum("imc,imd->mcd", Y[r], Y[r]) for r in rs}
gt, At = sum(gg.values()), sum(AA.values())
S = {k: np.full((43, len(glob), 29), np.nan, np.float32) for k in ("mean", "ridge")}
for l in LAGS:
    for k in "01t":
        keep[f"H_{l}_{k}"] = np.full((len(glob), 1856), np.nan, np.float16)
keep["H_0_t"] = np.full((len(glob), 1856), np.nan, np.float16)
for c in rs:
    f = np.load(D + f"changes/{run}_{c:03d}.npz", allow_pickle=False)
    qq, sc = f["q"], f["scale"] / 3e-5
    tot = (qq * sc[:, None].astype(np.float32)).transpose(1, 0, 2).reshape(OUT, -1).astype(np.float32)
    tot /= np.sqrt((tot**2).mean())
    Ht = x @ tot
    del tot
    Hp = []
    if n[c - 1] == 14:
        tau, _ = undo.ratio(np.bincount(np.abs(qq.astype(np.int16)).ravel(), minlength=128).astype(float))
        pics = undo.split(qq, sc, tau)
        for p in pics:
            p /= np.sqrt((p**2).mean())
            Hp.append(x @ p)
        del pics, p
    m = slice(off[c - 1], off[c])
    keep["H_0_t"][m] = Ht[m]
    if c % 6 == 1 or c > 41:
        G0 = R[c].G
        H0 = np.stack(R[c].H)
        mine = np.stack([y[m] for y in (Hp if Hp else [Ht])])
        say(
            c,
            "relative difference to the stored file: G %.5f H %.5f"
            % (np.linalg.norm(KK[m, m] - G0) / np.linalg.norm(G0), np.linalg.norm(mine - H0) / np.linalg.norm(H0)),
        )
    for l in LAGS:
        r = c - l  # lag = round of the change - round of the responses
        if 1 <= r <= 43:
            m = slice(off[r - 1], off[r])
            keep[f"H_{l}_t"][m] = Ht[m]
            if Hp:
                keep[f"H_{l}_0"][m], keep[f"H_{l}_1"][m] = Hp[0][m], Hp[1][m]
    for r in rs:
        m = slice(off[r - 1], off[r])
        o = Round()
        o.__dict__.update(R[r].__dict__)
        o.H = [y[m].astype(float) for y in Hp] if (Hp and o.n == 14) else [Ht[m].astype(float)]
        y = rows(o)
        gr = gt - gg[r] - (gg[c] if c != r else 0)
        Ar = At - AA[r] - (AA[c] if c != r else 0)
        lam = np.trace(Ar, axis1=1, axis2=2) / 64
        S["mean"][c - 1, m] = np.einsum("imc,mc->im", y, gr)
        S["ridge"][c - 1, m] = np.einsum("imc,mc->im", y, np.linalg.solve(Ar + lam[:, None, None] * np.eye(64), gr[..., None])[..., 0])
np.savez(OUT_ + f"other_step_{run}.npz", **keep, **{"S_" + k: S[k] for k in S})
import resource

say("end; most memory %.2f GB" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6))
