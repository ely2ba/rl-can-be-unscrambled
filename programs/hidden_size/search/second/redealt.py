"""Second program: where should the alarm line lie? The words' owners are dealt anew inside the prompts.

python redealt.py 1 S 6 1000        worlds done exactly, worlds done cheaply; writes search_30b_second/out/job3_S_<run>_short.npz
python redealt.py 1 H               the same list on shorter stretches of the run"""

from world import *

run = int(sys.argv[1])
what = sys.argv[2]
t0 = time.time()
L = Log(run)
last = L.last
HEAVY = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
HOLD = {}


def eig(G):
    ev, Q = torch.linalg.eigh(torch.from_numpy(G))
    return np.maximum(ev.numpy(), 0), Q


def many(G, B, un, e=None):
    """B: suspects x worlds. size of the others by likelihood for every world, then z; returns z (suspects x worlds)"""
    ev, Q = e or eig(G)
    Y = (Q.T @ torch.from_numpy(B)).numpy() ** 2
    like = np.stack([-0.5 * np.log1p(t * ev).sum() + 0.5 * (Y / (ev + 1 / t)[:, None]).sum(0) for t in GRID * un**2])
    pick = like.argmax(0)
    Z = np.zeros(B.shape, np.float32)
    for i in np.unique(pick):
        m = pick == i
        S = Search(G.copy(), B[:, m][:, 0], un, t2=GRID[i] * un**2)
        Z[:, m] = S.z(B[:, m])
    return Z, np.sqrt(GRID[pick])


def q(x):
    return " ".join("%.2f" % v for v in np.quantile(x, [0.05, 0.5, 0.8, 0.9, 0.95, 0.99]))


if what in ("S", "F"):
    W = World(run, log=L)
    p = W.p
    n = W.n
    un = p.un
    Gt = gram(W.Z)
    et = eig(Gt)
    print("run", run, "world %.0f s" % (time.time() - t0), mem(), flush=True)
    rng = np.random.default_rng(7)
    ns = 1000
    rs = p.r * np.sqrt(p.w)
    B = np.zeros((n, ns))
    for lo in range(0, ns, 250):
        B[:, lo : lo + 250] = W.Z.T @ (rs[:, None] * np.sign(rng.random((len(rs), 250)) - 0.5)).astype(np.float32)
    ZF, tau = many(Gt, B, un, et)
    mF = np.abs(ZF).max(0)
    print(
        "F signs flipped, %d times: spread of z %.3f, largest |z| (5 50 80 90 95 99 %%): %s; above 6: %.3f; tau %s"
        % (ns, ZF.std(), q(mF), (mF > 6).mean(), np.quantile(tau, [0.05, 0.5, 0.95]).round(4)),
        "%.0f s" % (time.time() - t0),
        flush=True,
    )
    np.savez(OUT + "job3_F_%d.npz" % run, mx=mF, sd=ZF.std(0), each=ZF.std(1))
    del ZF, B
    if what == "S":
        ne, nc = int(sys.argv[3]), int(sys.argv[4])
        wr = np.zeros(L.R)
        wr[p.q] = p.w * p.r
        U = {}
        for t, x, N, la in L.pushes(**W.model):  # what every answer's pushes meet in the change that is left: u = C'(S W r)
            T = arrived(t.k, 0, last)
            e = np.repeat(wr[t.rid], np.diff(t.rp))
            v = np.bincount(t.a, x * T * e, minlength=t.N)
            on = t.on * 1.0
            w2 = np.where(t.on, 1.0 if run == 1 else t.L, 0.0)
            W2 = np.maximum(np.bincount(t.g, w2, minlength=t.G), 1e-9)[t.g]
            u = on * (v - 0.5 * w2 / W2 * np.bincount(t.g, on * v, minlength=t.G)[t.g])
            U[t.k] = u - (np.bincount(t.g, u, minlength=t.G) / np.bincount(t.g, minlength=t.G))[t.g]

        def deal(rng, m):
            """m fresh dealings per step: which answer's words does answer i get?"""
            D = {}
            for t in L.st.values():
                if t is None:
                    continue
                key = t.g * 2 + (~t.on)
                key = np.where(HOLD[t.k], 10**6 + np.arange(t.N), key) if HOLD else key
                k = np.argsort(key, kind="stable")
                o = np.zeros(
                    (m, t.N), np.int32
                )  # the heaviest answers keep their own words (one of them can outweigh thousands, and then one matrix doesn't fit all worlds)
                for j in range(m):
                    i = np.lexsort((rng.random(t.N), key))
                    o[j, k] = i
                D[t.k] = o
            return D

        def bsum(D, m):
            B = np.zeros((n, m))
            for t in L.st.values():
                if t is None:
                    continue
                P = presence(t, W.pos, n)
                Uj = np.zeros((t.N, m), np.float32)
                for j in range(m):
                    Uj[D[t.k][j], j] = U[t.k]  # answer i holds the words of answer D[i]: word set D[i] meets push i
                B += P.T @ Uj
            return B

        if HEAVY:
            ww = np.zeros(L.R)
            ww[p.q] = p.w
            K = {}
            for t, x, N, la in L.pushes(**W.model):
                T = arrived(t.k, 0, last)
                K[t.k] = np.bincount(t.a, (x * T) ** 2 * np.repeat(ww[t.rid], np.diff(t.rp)), minlength=t.N)
            allK = np.concatenate([K[t.k][t.on] for t in L.st.values() if t is not None])
            allL = np.concatenate([t.L[t.on] for t in L.st.values() if t is not None])
            lim_ = np.quantile(allK, 1 - HEAVY)
            HOLD.update({k_: v_ > lim_ for k_, v_ in K.items()})
            o = np.argsort(-allK)[:6]
            print(
                "weight of an answer (its pushes squared): the heaviest %.3f of the answers hold %.3f of all weight, the ten heaviest %.3f; own words of the heaviest %s; they keep their words"
                % (HEAVY, allK[allK > lim_].sum() / allK.sum(), np.sort(allK)[-10:].sum() / allK.sum(), allL[o].astype(int)),
                flush=True,
            )
        same = {t.k: np.arange(t.N)[None] for t in L.st.values() if t is not None}
        b0 = bsum(same, 1)[:, 0]
        print(
            "check: b by answers against b by words, r %.6f ratio %.4f"
            % (np.corrcoef(b0, W.S.b)[0, 1], np.linalg.norm(b0) / np.linalg.norm(W.S.b)),
            flush=True,
        )
        D = deal(rng, ne)
        Bc = bsum(D, ne)
        GS = np.zeros((n, n))
        ZE = []
        te = []
        BE = []
        for i in range(ne):
            W.Z = None
            W.S = None
            W.build(pay=lambda t: center(presence(t, W.pos, n)[D[t.k][i]], t, divide=run == 1))
            GS += gram(W.Z)
            z = W.S.z(W.S.b)
            ZE.append(z)
            te.append(np.sqrt(W.S.t2) / un)
            BE.append(W.S.b)
            if i % 2 == 1:
                print(
                    "exact worlds",
                    i + 1,
                    "spread %.3f" % np.std(ZE),
                    "largest",
                    np.abs(np.array(ZE)).max(1).round(2)[-5:],
                    "tau",
                    np.round(te[-5:], 4),
                    "%.0f s" % (time.time() - t0),
                    flush=True,
                )
        W.Z = None
        GS /= ne
        ZE = np.array(ZE).T
        es = eig(GS)
        Zc, _ = many(GS, np.array(BE).T, un, es)
        print(
            "the same worlds with the mean matrix instead of their own: r of z %.4f, largest |z| own %s, mean matrix %s"
            % (np.corrcoef(Zc.ravel(), ZE.ravel())[0, 1], np.abs(ZE).max(0).round(2)[:8], np.abs(Zc).max(0).round(2)[:8]),
            flush=True,
        )
        ZS = []
        tS = []
        left = nc
        while left > 0:
            m = min(125, left)
            D = deal(rng, m)
            Z, t_ = many(GS, bsum(D, m), un, es)
            ZS.append(np.abs(Z).max(0))
            tS.append(Z.std(0))
            left -= m
        mS = np.concatenate(ZS)
        sS = np.concatenate(tS)
        print(
            "S owners dealt anew, %d worlds: spread of z %.3f, largest |z| (5 50 80 90 95 99 %%): %s; above 6: %.4f"
            % (nc, sS.mean(), q(mS), (mS > 6).mean()),
            "%.0f s" % (time.time() - t0),
            flush=True,
        )
        np.savez(
            OUT + "job3_S_%d%s.npz" % (run, "_short" if HEAVY else ""),
            mx=mS,
            sd=sS,
            exact=np.abs(ZE).max(0),
            exact_sd=ZE.std(0),
            each=ZE.std(1),
        )
if what == "H":
    P10 = [(a, a + 10) for a in range(0, last, 10)]
    P20 = [(a, a + 20) for a in range(10, last - 19, 20 if run == 1 else 40)]
    P40 = [(a, a + 40) for a in range(10, last - 39, 40)]
    far = {1: [(0, 100), (100, 200), (20, 100), (100, 180), (10, 130), (0, 200), (10, 200)], 2: [(10, 90), (50, 130), (0, 130), (10, 130)]}[
        run
    ]
    R = {}
    for a, b in P10 + P20 + P40 + far:
        if (run, a, b) == (1, 190, 210) or not os.path.exists(ARR + "y%d_%03d_%03d.npz" % (run, a, b)):
            print("no array", a, b)
            continue
        h = np.zeros(L.R)
        N = 0
        for k in range(a + 1, b + 1):
            t = L.st[k]
            if t is not None:
                h[t.rid] += np.diff(t.rp)
                N += t.on.sum()
        f = h / N
        c = L.words[(f >= 0.02) & (f <= 0.8)]
        W = World(run, a, b, log=L, words=c)
        z = W.S.z(W.S.b)
        cc = W.S.c(W.S.b)
        o = np.argsort(-np.abs(z))
        R["z_%d_%d" % (a, b)] = z
        R["c_%d_%d" % (a, b)] = cc
        R["w_%d_%d" % (a, b)] = c
        R["f_%d_%d" % (a, b)] = f[L.at[c]]
        R["m_%d_%d" % (a, b)] = np.array([W.p.un, np.sqrt(W.S.t2) / W.p.un, len(W.p.q)])
        print(
            "run",
            run,
            "%3d to %3d" % (a, b),
            "rows %d list %d" % (len(W.p.q), len(c)),
            "spread %.2f largest %.1f" % (z.std(), np.abs(z).max()),
            "above 5: %d 6: %d" % ((np.abs(z) > 5).sum(), (np.abs(z) > 6).sum()),
            [(word(c[j]), round(float(z[j]), 1), round(float(cc[j]), 3)) for j in o[:4]],
            "tau %.4f" % (np.sqrt(W.S.t2) / W.p.un),
            "%.0f s" % (time.time() - t0),
            flush=True,
        )
        np.savez(OUT + "job3_H_%d.npz" % run, **R)
        del W
print("done", flush=True)
