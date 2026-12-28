"""Repair-30B, second program, step 6: the whole output matrix of all checkpoints of a run, once, block of rows by block of rows.

    python passB.py <run>        13 GB of traffic for run 1

For every pair of checkpoints and every kept row: y = change along the grid's own direction (in 1e-6), y2 = along the direction known
beforehand, sd = expected error of y from the usual change of the row's entries and the rounding, rd = the rounding part of it, U = usual
change of the row's finest entries, moved = numbers of the row that changed.

writes  WORK/second/out/y<run>_<a>_<b>.npz, mean_rows_<run>.npz"""

import sys
from net import *
from dirs import *
from pairs import *

run = int(sys.argv[1])
t0 = time.time()
S = SAVES[run]
P = pairs(run)
G = np.load(O + "griddirs_%d.npz" % run)
KN = np.load(os.path.dirname(os.path.abspath(__file__)) + "/../../full_weights/full_direction.npy")
KN = torch.from_numpy(KN).float()
KN = KN / KN.norm() * DM**0.5
B = {p: torch.stack([torch.from_numpy(G["%s_%d_%d" % grid(*p)]).float(), KN], 1) for p in P}
rows = np.load(O + "rows.npy")
use = np.load(O + "writers.npz")["u%d" % run].sum(0).astype(np.float32)
use = np.zeros(V, np.float32) + use
top = np.load(O + "top.npy")
top = top[top < 32768]
TX = np.load(O + "top_1.npy", mmap_mode="r")
TY = np.load(O + "top_2.npy", mmap_mode="r")
at = lambda k: TX[k // 10] if run == 1 or k == 0 else TY[k // 10 - 1]
FL = {}
for a, b in P:
    x = at(a)
    FL[a, b] = 0.25 * float(row_size(f32(at(b)) - f32(x), step(x))[0].median())
print(
    "floors of the usual change (1e-6)",
    {p: round(v * 1e6, 2) for p, v in FL.items() if p[0] in (0, 10)},
    "%.0f s" % (time.time() - t0),
    flush=True,
)
T = [Tab(run, k, "lm_head.weight") for k in S]
R = {p: {k: np.zeros(len(rows), np.float32) for k in ("y", "y2", "sd", "rd", "U")} | {"moved": np.zeros(len(rows), np.int16)} for p in P}
m1 = torch.zeros(DM)
m2 = torch.zeros(DM)
NB = 64
n = V // NB
tn = 0
EX = torch.arange(-30, 1).float()
SS = torch.exp2(EX)  # rounding steps 2^-30 .. 1
for i in range(NB):
    r0 = i * n
    z = np.flatnonzero((rows >= r0) & (rows < r0 + n))
    lo = rows[z] - r0
    q = time.time()
    X = []
    for k, t in enumerate(T):
        x = t.rows(r0, r0 + n)
        if k == 1:
            f = f32(x)
            m1 += f.sum(0)
            m2 += torch.from_numpy(use[r0 : r0 + n]) @ f
            del f
        X.append(x[lo])
    tn += time.time() - q
    E = torch.from_numpy(np.clip(((X[1] >> 7) & 0xFF).astype(np.int64) - 134 + 30, 0, 30))
    F = [f32(x) for x in X]
    fr, fc = np.nonzero(E.numpy() <= 11)
    fr, fc = torch.from_numpy(fr), torch.from_numpy(fc)
    nf = torch.bincount(fr, minlength=len(lo)).float()  # finest entries: step <= 2^-19
    H = torch.zeros(len(lo), 31).scatter_add_(1, E, (KN**2).expand(len(lo), DM).contiguous())
    for p in P:
        a, b = S.index(p[0]), S.index(p[1])
        o = R[p]
        o["moved"][z] = (X[a] != X[b]).sum(1)
        D = F[b] - F[a]
        U = torch.sqrt(torch.bincount(fr, D[fr, fc] ** 2, minlength=len(lo)).float() / nf.clamp(min=1))
        u = U.clamp(min=FL[p])[:, None]
        L = torch.where((SS <= 2 * u) | (SS <= 2.0**-19), 1 / (SS**2 / 12 + u**2), torch.zeros(1))
        w = torch.gather(L, 1, E)
        be = B[p]
        pr = (w @ (be**2)).clamp(min=1e-20)
        D *= w
        y = (D @ be) / pr * 1e6
        o["y"][z] = y[:, 0].numpy()
        o["y2"][z] = y[:, 1].numpy()
        o["sd"][z] = (pr[:, 0] ** -0.5 * 1e6).numpy()
        o["rd"][z] = ((H * L**2 * SS**2 / 12).sum(1).sqrt() / pr[:, 1] * 1e6).numpy()
        o["U"][z] = (U * 1e6).numpy()
    print(i, len(lo), "%.0f s, network %.0f s" % (time.time() - t0, tn), flush=True)
    del X, F
np.savez(O + "mean_rows_%d.npz" % run, all=(m1 / V).numpy(), used=(m2 / use.sum()).numpy())
for p in P:
    np.savez_compressed(O + "y%d_%03d_%03d.npz" % (run, *p), **{k: (v if k == "moved" else v.astype(np.float16)) for k, v in R[p].items()})
print("done %.0f s" % (time.time() - t0), flush=True)
