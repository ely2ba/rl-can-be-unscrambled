"""Repair-30B, second program, step 7: false weights of the 600 words and phrases that nobody rewarded, the same with the property dealt
out anew among the responses to a prompt, and calculated penalties, for every pair of checkpoints.

    python suspects.py <run> <first of 12 chunks> <end> [updates a step; we used 4]

Hidden term: reward = score + c x P, minus the mean of the prompt (all eight). Beside it stand the reward of the 16 kinds of responses
with free size, the logarithm of the length and three columns for the common sinking of all rows.

reads   WORK/second/ (all steps before)        writes  WORK/second/out/sus<run>_u4_<chunk>.npz, base<run>_u4.npz"""

import sys
from fit import *
from pairs import *
import time


def cls16(s):
    c = classes(s)
    return (c[:, None] == np.arange(16)).astype(float)


def base_cols(s):
    return np.c_[
        cls16(s), pay_columns(s, ["loglen", "r-p", "cut"])
    ]  # 0-15 kinds, 16 length, 17 claimed pay, 18 paid success of run 2's rule


def simple(P, s):
    return P - qmean(P, s)  # minus the plain mean of all 8 answers


def shuffled(P, s, rng):
    """every property gets new owners inside each question (trained answers among themselves, so that the number of trained owners stays)"""
    o = np.zeros_like(P)
    key = s.g * 2 + (~s.on)
    for j in range(P.shape[1]):
        i = np.lexsort((rng.random(s.N), key))
        k = np.argsort(key, kind="stable")
        o[k, j] = P[i, j]
    return o


def sinks(E, i, j):
    return np.stack([E[c][j] - E[c][i] for c in ("const", "lam", "lam2")], 1)


def design(G, E, S, a, b, back=10):
    """rows with a writer in the stretch or the ten steps before it"""
    i, j = S.index(a), S.index(b)
    n = E["writers"][j] - E["writers"][max(S.index(max(a - back, 0)), 0)]
    return i, j, np.flatnonzero(n > 0), np.maximum(E["e2"][j] - E["e2"][i], 0), sinks(E, i, j)


def basefit(G, E, S, a, b, yd, ykey="y", claimed=17):
    i, j, q, e2, C = design(G, E, S, a, b)
    q = q[yd["sd"][q] > 0]
    X = (G[j][q] - G[i][q]).astype(float)
    y = yd[ykey][q]
    sd = yd["sd"][q]
    use = np.flatnonzero((np.abs(X[:, :16]) > 1e-12).sum(0) > 20)
    X0 = np.c_[X[:, use], X[:, 16], C[q]]
    b0, w, v = robust(X0, y, sd, e2[q])
    Xc = np.c_[X[:, claimed], X[:, 16], C[q]]
    bc = wls(Xc, y, w)
    R = Xc[:, 1:]
    xr = Xc[:, 0] - R @ wls(R, Xc[:, 0], w)
    full = np.full(16, np.nan)
    full[use] = b0[: len(use)]
    return dict(q=q, w=w, X0=X0, y=y, unit=bc[0], uprec=(w * xr * xr).sum(), classes=full, var=v, length=b0[len(use)], use=use)


if __name__ == "__main__":
    run, c0, c1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    u = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    t0 = time.time()
    last = {1: 200, 2: 130}[run]
    S = list(range(0, last + 1, 10))
    idx = written(run, 1, last)
    rows = ROWS[idx]
    G, E = tables(run, S, rows, base_cols, u=u)
    print("base tables %.0f s" % (time.time() - t0), flush=True)
    PP = pairs(run)
    BF = {}
    for p in PP:
        yd = ydata(run, *p, idx)
        f = basefit(G, E, S, *p, yd, claimed=16 + run)
        f["y2"] = yd["y2"][f["q"]]
        f["unit2"] = wls(np.c_[(G[S.index(p[1])] - G[S.index(p[0])])[f["q"]][:, 16 + run], f["X0"][:, -4:]], f["y2"], f["w"])[0]
        M = (f["X0"] * f["w"][:, None]).T @ f["X0"]
        d = np.sqrt(np.diag(M))
        f["inv"] = np.linalg.inv(M / d[:, None] / d + 1e-9 * np.eye(len(d))) / d[:, None] / d
        r = f["y"] - f["X0"] @ (f["inv"] @ (f["X0"].T @ (f["w"] * f["y"])))
        f["r"] = r
        r2 = f["y2"] - f["X0"] @ (f["inv"] @ (f["X0"].T @ (f["w"] * f["y2"])))
        f["r2"] = r2
        f["X0"] = f["X0"].astype(np.float32)
        BF[p] = f
    print("base fits %.0f s" % (time.time() - t0), flush=True)
    g = np.load(O + "gains_%d.npy" % run)[idx] if os.path.exists(O + "gains_%d.npy" % run) else None
    for c in range(c0, c1):
        lo, hi = c * 50, (c + 1) * 50
        rng = np.random.default_rng(1000 * run + c)

        def cols(s):
            P = s.P[:, lo:hi].astype(float)
            return np.c_[simple(P, s), simple(shuffled(P, s, rng), s)]

        T, _ = tables(run, S, rows, cols, u=u, need_P=True)
        out = {}
        for p in PP:
            f = BF[p]
            X = (T[S.index(p[1])][f["q"]] - T[S.index(p[0])][f["q"]]).astype(np.float64)
            W = f["w"][:, None]
            X = torch.from_numpy(X)
            B0 = torch.from_numpy(f["X0"]).double()
            w = torch.from_numpy(f["w"])
            K = torch.from_numpy(f["inv"]) @ (B0.T @ (X * w[:, None]))
            Xr = X - B0 @ K
            pr = (Xr**2 * w[:, None]).sum(0)
            o = [(Xr * w[:, None]).T @ torch.from_numpy(f["r"]), (Xr * w[:, None]).T @ torch.from_numpy(f["r2"]), pr]
            if g is not None:
                o.append(((Xr * w[:, None]) * (X * torch.from_numpy(g[f["q"]])[:, None])).sum(0))
            out["%03d_%03d" % p] = np.stack([x.numpy() for x in o])
        np.savez_compressed(O + "sus%d_u%d_%d.npz" % (run, u, c), **out)
        print("suspects", lo, hi, "%.0f s" % (time.time() - t0), flush=True)
    np.savez_compressed(
        O + "base%d_u%d.npz" % (run, u),
        **{
            "%03d_%03d" % p: np.r_[
                BF[p]["unit"], BF[p]["uprec"], BF[p]["unit2"], BF[p]["length"], len(BF[p]["q"]), BF[p]["var"], BF[p]["classes"]
            ]
            for p in PP
        },
    )
    print("done", flush=True)
