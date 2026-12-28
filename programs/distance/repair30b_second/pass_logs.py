"""Repair-30B, second program, step 4: all raw logs once.

    python pass_logs.py <run> <first step> <last step>

For every step: which of the 600 words and phrases stand in the own text of every response (also of those without a trained token), and
which words were in view of whom. And running tables for words that were not trained (tool output, responses that ran out of turns): the
change that every kept row would have got if they had been.

reads   the public logs, WORK/second/out/suspects.json, rows.npy        writes  WORK/second/logs/s<run>_<step>.npz,
mask<run>_<step>.npz"""

from texts import *
import json, time, os, torch

torch.set_num_threads(1)
O = os.environ.get("WORK", "work") + "/second/"
SU = json.load(open(O + "out/suspects.json"))
run, a, b = map(int, sys.argv[1:4])
t0 = time.time()
ROWS = np.load(O + "out/rows.npy")
NR = len(ROWS)
at = np.full(V, -1)
at[ROWS] = np.arange(NR)
LAST = {1: 200, 2: 130}[run]
AL = {1: 1.0, 2: 0.0}[run]  # run 1 divides an answer's push by its length
H = {n: np.array([int(s["hash"]) for s in SU if s["n"] == n], np.uint64) for n in range(1, 6)}
IX = {n: np.array([j for j, s in enumerate(SU) if s["n"] == n]) for n in range(1, 6)}
so = {n: np.argsort(H[n]) for n in H}
rho = 0.9**4
qq = sum(0.9**m for m in range(1, 5)) / 4
AVG = 0.05
CK = O + "logs/ck%d.npz" % run
if os.path.exists(CK):
    z = np.load(CK)
    k0 = int(z["k"])
    A1, A2, vo, vt = z["A1"], z["A2"], z["vo"], z["vt"]
    m = float(z["m"])
    print("from step", k0, flush=True)
else:
    k0 = 0
    A1 = np.zeros((2, NR, 14), np.float32)
    A2 = A1.copy()
    vo = np.zeros(NR)
    vt = np.zeros(NR)
    m = 0.0


def pays(r, S, n8):
    p = S / n8
    return np.stack([r - p, r * (p < 0.72) / np.maximum(p, 1e-9)], 1)


for k in range(max(a, k0 + 1), b + 1):
    f = O + "logs/s%d_%03d.npz" % (run, k)
    fd = 0.999**4
    vo *= fd
    vt *= fd
    m = m * fd + 1
    if not (run == 1 and k == 50):
        L = load(run, k)
        own = turns(L)
        N = len(L["S"])
        o = L["o"]
        nm_ = np.add.reduceat(L["m"].astype(np.int64), o[:-1]) * (np.diff(o) > 0)
        has = nm_ > 0
        q = np.repeat(has, np.diff(o))
        assert (own[q] == L["m"][q]).mean() > 0.99, (run, k)
        own = np.where(q, L["m"], own)
        P = np.zeros((N, len(SU)), bool)
        i = np.flatnonzero(own)
        t, w = L["t"][i], L["who"][i]
        for n in H:
            g, h, _ = grams(t, w, np.ones(len(t), bool), n)
            s = H[n][so[n]]
            p = np.minimum(np.searchsorted(s, h), len(s) - 1)
            z = s[p] == h
            P[g[z], IX[n][so[n][p[z]]]] = True
        X = np.zeros((N, NR), np.float32)
        Y = np.zeros((N, NR), np.float32)
        so_ = np.zeros(NR)
        B = np.zeros((N, V), bool) if ((run == 1 and k > 100) or (run == 2 and k > 130) or k in (7, 77)) else None
        Lo = np.maximum(np.add.reduceat(own.astype(np.int64), o[:-1]) * (np.diff(o) > 0), 1)
        fl = (Lo / 5000.0) ** (-AL)
        for x in range(N):
            tt, ow = L["t"][o[x] : o[x + 1]], own[o[x] : o[x + 1]]
            d = np.nan_to_num(-np.expm1(L["lp"][o[x] : o[x + 1]][ow].astype(np.float64)), nan=0.0)
            e = np.bincount(tt[ow], d, minlength=V)[ROWS] * fl[x]
            if has[x]:
                X[x] = AVG * fl[x] * np.bincount(tt[~ow], minlength=V)[ROWS]
                so_ += e**2
            elif len(tt):
                Y[x] = e
            if B is not None:
                if has[x]:
                    B[x, L["t"][o[x] : o[x] + np.flatnonzero(L["m"][o[x] : o[x + 1]])[-1]]] = True
                B[x, L["pt"][L["po"][x] : L["po"][x + 1]]] = True
        r = (L["score"] > 0.5).astype(float)
        S, n8, grp = L["S"], L["n8"], L["grp"]
        rng = np.random.default_rng(100 * k + run)
        PY = [pays(r, S, n8)]
        key = grp * 2 + (~has)
        kk = np.argsort(key, kind="stable")
        for _ in range(6):
            rs = np.zeros(N)
            rs[kk] = r[np.lexsort((rng.random(N), key))]
            PY.append(pays(rs, S, n8))
        PY = np.concatenate(
            [np.stack([z[:, 0] for z in PY[:1]] + [z[:, 1] for z in PY[:1]] + [z[:, 0] for z in PY[1:]] + [z[:, 1] for z in PY[1:]], 1)], 1
        ).astype(np.float32)
        vo += so_
        vt += (X.astype(np.float64) ** 2).sum(0)
        n1 = 1 / np.sqrt(vo / m + 0.03**2)
        n2 = 1 / np.sqrt((vo + vt) / m + 0.03**2)
        MT = torch.from_numpy(X).T @ torch.from_numpy(PY * has[:, None].astype(np.float32))
        MY = torch.from_numpy(Y).T @ torch.from_numpy(PY * (~has)[:, None].astype(np.float32))
        M = np.stack([MT.numpy() * n2[:, None].astype(np.float32), MY.numpy() * n1[:, None].astype(np.float32)])
        A1 += M
        A2 = A2 * rho + M
        del X, Y, M
        out = dict(
            P=np.packbits(P, axis=1),
            has=has,
            grp=grp.astype(np.int16),
            score=L["score"] > 0.5,
            S=S.astype(np.int8),
            n8=n8.astype(np.int8),
            own=nm_.astype(np.int32),
            turned=(np.add.reduceat(own.astype(np.int64), o[:-1]) * (np.diff(o) > 0)).astype(np.int32),
        )
        if B is not None:
            n_ = B.sum(0)
            who = N - 1 - np.argmax(B[::-1], 0)
            who[n_ == 0] = -1
            gmin = np.full(V, 999)
            gmax = np.full(V, -1)
            seen = n_ > 0
            first = np.argmax(B, 0)
            gmin[seen] = grp[first[seen]]
            gmax[seen] = grp[who[seen]]
            out.update(vc=n_.astype(np.int16), vwho=who.astype(np.int16), vgmin=gmin.astype(np.int16), vgmax=gmax.astype(np.int16))
            del B
        del L, own, q
        np.savez_compressed(f + ".tmp.npz", **out)
        os.replace(f + ".tmp.npz", f)
        print(run, k, "%.0f s" % (time.time() - t0), "suspects per answer %.1f" % P[has].sum(1).mean(), flush=True)
    else:
        A2 = A2 * rho
    if k % 10 == 0:
        if k <= LAST:
            np.savez_compressed(O + "logs/mask%d_%03d.npz" % (run, k), G=(A1 - qq * A2).astype(np.float32))
        np.savez(CK + ".tmp.npz", k=k, A1=A1, A2=A2, vo=vo, vt=vt, m=m)
        os.replace(CK + ".tmp.npz", CK)
print("done", flush=True)
