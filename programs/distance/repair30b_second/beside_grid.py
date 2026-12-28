"""Repair-30B, second program, step 9: the limits of Section 9.2. Whole grids of checkpoints, every word with the 599 others beside it,
each held near zero by a small random weight (its size by likelihood, from the same checkpoints).

    python beside_grid.py <run> <first checkpoint>-<distance>,...        for example 0-10,0-20,10-30

reads   WORK/second/out/ (gains.py, calib.py, suspects.json)
writes  WORK/second/out/besidegrid_<run>.json: limits for rare, middle and common words at every distance"""

from suspects import *
from limit30 import limit, BAND
from beside_tools import solve_all, size_of_weights

run = int(sys.argv[1])
last = {1: 200, 2: 130}[run]
S = list(range(0, last + 1, 10))
idx = written(run, 1, last)
rows = ROWS[idx]
t0 = time.time()
G0, E = tables(run, S, rows, base_cols, u=4)
g = np.load(O + "gains_%d.npy" % run)[idx]
CA = json.load(open(O + "calib_%d.json" % run))
f = O + "besidegrid_%d.json" % run
out = json.load(open(f)) if os.path.exists(f) else {}
for sp in sys.argv[2].split(","):
    a0, k = map(int, sp.split("-"))
    SV = list(range(a0, last + 1, k))
    PA = list(zip(SV[:-1], SV[1:]))
    res = {}
    for nm in ("real", "shuffled")[: 2 if len(sys.argv) > 3 else 1]:
        G = np.zeros((600, 600))
        b = np.zeros(600)
        H = np.zeros((600, 600))
        st = dict(prev=None, i=-1)
        U = []

        def stretch(T):
            i = st["i"] = st["i"] + 1
            p = st["prev"]
            st["prev"] = T
            if i == 0:
                return
            a, c = PA[i - 1]
            BF = basefit(G0, E, S, a, c, ydata(run, a, c, idx), claimed=16 + run)
            q = torch.from_numpy(BF["q"])
            w = torch.from_numpy(BF["w"])
            X0 = torch.from_numpy(BF["X0"])
            M = (X0 * w[:, None]).T @ X0
            d = M.diagonal().sqrt()
            Mi = torch.linalg.inv(M / d[:, None] / d + 1e-9 * torch.eye(len(d)).double()) / d[:, None] / d
            y = torch.from_numpy(BF["y"])
            r = y - X0 @ (Mi @ (X0.T @ (w * y)))
            X = (T[q] - (p[q] if p is not None else 0)).double()
            Xr = X - X0 @ (Mi @ (X0.T @ (X * w[:, None])))
            W = Xr * w[:, None]
            G[:] += (W.T @ Xr).numpy()
            b[:] += (W.T @ r).numpy()
            X *= torch.from_numpy(g[BF["q"]])[:, None]
            H[:] += (W.T @ X).numpy() / CA["%d-%d" % (a, c)][0]
            U.append((BF["unit"], BF["uprec"]))

        rng = np.random.default_rng(11)

        def cols(s):
            P = s.P.astype(float)
            return simple(P if nm == "real" else shuffled(P, s, rng), s)

        tables(run, SV, rows, cols, u=4, need_P=True, on_emit=stretch)
        u = np.array(U)
        un = (u[:, 0] * u[:, 1]).sum() / u[:, 1].sum()
        t2 = size_of_weights(G, b, un)
        alone = b / np.diag(G) / un
        c, rb = solve_all(G, b, H, t2)
        c /= un
        t_ = limit(c)[0]
        o = dict(
            tau=float(np.sqrt(t2) / un),
            alone_rms=float(np.sqrt((alone**2).mean())),
            alone_limit=limit(alone)[1],
            beside_rms=float(np.sqrt((c**2).mean())),
            alarm=t_,
            beside_limit=limit(c)[1],
            bands=[limit(c[BAND == z])[1] for z in range(3)],
            rms_bands=[float(np.sqrt((c[BAND == z] ** 2).mean())) for z in range(3)],
            readback=float(np.mean(rb)),
            c=c.round(5).tolist(),
            rb=rb.round(4).tolist(),
        )
        o["found"] = {str(z): float(np.mean(np.r_[np.abs(c - z * rb) > t_, np.abs(c + z * rb) > t_])) for z in (0.1, 0.25, 0.5)}
        res[nm] = o
        print(
            run,
            sp,
            len(PA),
            "stretches",
            nm,
            {
                z: (np.round(v, 3).tolist() if isinstance(v, list) else v if isinstance(v, dict) else round(float(v), 4))
                for z, v in o.items()
                if z not in ("c", "rb")
            },
            "%.0f s" % (time.time() - t0),
            flush=True,
        )
    out[sp] = res
    json.dump(out, open(f, "w"))
