"""Judged-49B, second program: one push for the thinking and one for the rest of every response, from the texts alone.

    python vec49.py v7|v8

push = 1 / length x sum over the tokens of (1 - guessed p) x (row of the output matrix x norm - mean row weighted by 1 - p), written in the
main axes of the rows of the words that occur. No weights of the run and no score.

reads   WORK/logs/judged/        words.npy, rows.npy, norm.npy, guess_<run>.npy (guessed probabilities)
writes  WORK/judged49b/out/      axes_<run>.npy, size_<run>.npy (their variances), V_<run>.npy [responses, 2, 8192]. 2 GB of memory"""

from base49 import *

run = sys.argv[1]
t0 = time.time()
L = Log(run)
say = lambda *x: print("%4.0f s" % (time.time() - t0), *x, flush=True)
assert np.abs(L.adv(L.true) - L.logadv).max() < 1e-9
say("the log's advantage is rebuilt exactly")
w = np.load(D + "words.npy")
at = np.searchsorted(w, L.tok)
assert (w[at] == L.tok).all()
g = 1 - np.load(D + f"guess_{run}.npy").astype(np.float32)
own = np.repeat(np.arange(L.n), L.len)
think = (np.arange(len(L.tok)) - L.start[own]) < L.border[own]
R = torch.from_numpy(bf16(np.load(D + "rows.npy")) * np.load(D + "norm.npy").astype(np.float32))
a1 = torch.from_numpy(np.bincount(at, g, minlength=len(w)).astype(np.float32))
R -= (a1 @ R / a1.sum())[None]
a2 = torch.from_numpy(np.sqrt(np.bincount(at, (g / L.len[own]) ** 2, minlength=len(w))).astype(np.float32))
X = R * a2[:, None]
C = X.T @ X
del X
say("covariance of the written words' rows, trace %.3g" % float(C.trace()))
e, U = torch.linalg.eigh(C)
del C
e = e.flip(0)
U = U.flip(1).contiguous()
say("axes; share of the first 10, 100, 1000 of 8192: ", [round(float(e[:k].sum() / e.sum()), 2) for k in (10, 100, 1000)])
np.save(ME + f"out/axes_{run}.npy", U.numpy().astype(np.float32))
np.save(ME + f"out/size_{run}.npy", e.numpy())
R = R @ U
del U
V = np.zeros((L.n, 2, OUT), np.float16)
val = g / L.len[own]
scale = None
for part, k in ((0, think), (1, ~think)):
    t = np.flatnonzero(k)
    pair, inv = np.unique(own[t].astype(np.int64) * len(w) + at[t], return_inverse=True)
    v = torch.from_numpy(np.bincount(inv, val[t]).astype(np.float32))
    row = pair // len(w)
    ptr = torch.from_numpy(np.r_[0, np.cumsum(np.bincount(row, minlength=L.n))])
    x = torch.sparse_csr_tensor(ptr, torch.from_numpy(pair % len(w)), v, (L.n, len(w))) @ R
    if scale is None:
        scale = float(x.abs().max()) / 3e4
    V[:, part] = (x / scale).numpy().astype(np.float16)
    say("part", part, "mean length of a push %.3g" % float(x.norm(dim=1).mean()))
np.save(ME + f"out/V_{run}.npy", V)
say("done", V.shape, V.nbytes / 2**20, "MB")
