"""All responses of a run solved together, checkpoints at any distance. A module.

Model: change n = sum over steps s of W[n,s] g_s, g_s = 1/T_s sum_i a_i v_i z_i'. X_n = change n - rho_n x change (n-1) holds only the
gradients of its own stretch and of the one before. Prior: every response brings a row of the same size (after scaling its v to
length 1, times |v|^p2 / T^p1). Noise: white, lam x (energy of the prior signal per 64 responses). Solved block by block, a
stretch with its two neighbors, by the block Thomas scheme."""

from lib import *


def xs(run, saves, W, rho, G):
    """yields n, X_n (20 x 5120 x 32) with rows multiplied by G; first change only used to clean the second"""
    a = B(run, saves[0])
    p = None
    for n in range(len(saves) - 1):
        b = B(run, saves[n + 1])
        d = b - a
        a = b
        yield n, ((d - np.float32(rho[n]) * p) if p is not None else d) * G
        p = d


def solve(run, saves, lr, V, s0, use, lam=0.1, p1=0, p2=0, T=None, G=None, scale=None, xiter=None, noise=0.0, Xout=None):
    """V[s-s0, 64, D]; use[s-s0, 64] = answers that count. scale: D numbers that multiply the columns of V. Returns rows a_i z_i in the unit 'per |v| and T' : [steps,64,mats,32]; steps before saves[1] are filled too but have little behind them"""
    W = weights(saves, lr)
    rho, U = cut(W, saves)
    import lib

    G = GAM[lib.MATS][:, :, None] if G is None else (G[lib.MATS] if len(G) == 32 else G)
    nb = len(saves) - 1
    S = V.shape[0]
    idx = [
        np.array([(s - s0, j) for s in range(max(saves[n], s0), saves[n + 1]) for j in np.flatnonzero(use[s - s0])], int).reshape(-1, 2)
        for n in range(nb)
    ]

    def rowsof(n):
        q = idx[n]
        v = np.array(V[q[:, 0], q[:, 1]], np.float32)
        v = v * scale if scale is not None else v
        l = np.linalg.norm(v, axis=1)
        return v / np.maximum(l, 1e-9)[:, None], l

    t = np.ones(S) if T is None else T / np.median(T[T > 0])
    wt = lambda n, l: l**p2 / np.maximum(t[idx[n][:, 0]], 1e-3) ** p1
    if p2:
        med = np.median(np.concatenate([rowsof(n)[1] for n in range(nb)]))
        wt = lambda n, l: (l / med) ** p2 / np.maximum(t[idx[n][:, 0]], 1e-3) ** p1
    u = lambda m, n: U[m][idx[n][:, 0] + s0].astype(np.float32)  # weight of the answers of stretch n in X_m
    out = None
    L = [None] * nb
    F = [None] * nb
    C = [None] * nb
    pv = None
    pl = None
    pw = None
    it = xs(run, saves, W, rho, G) if xiter is None else xiter
    RH = [None] * nb
    DG = [None] * nb
    LN = [None] * nb
    WW = [None] * nb
    for n, X in it:
        v, l = rowsof(n)
        w = wt(n, l).astype(np.float32)
        LN[n] = l
        WW[n] = w
        k = len(v)
        mats = X.shape[0]
        if out is None:
            out = np.zeros((S, 64, mats, X.shape[2]), np.float32)
        if n == 0:
            DG[0] = np.eye(k)
            RH[0] = np.zeros((k, mats * X.shape[2]))
            pv, pw = v, w
            continue  # first change: only a tail for the second
        r = np.maximum(np.sqrt((X.astype(np.float64) ** 2).mean((1, 2))), 1e-30)
        X = (X / r[:, None, None]).astype(np.float32)
        Y = X.transpose(1, 0, 2).reshape(X.shape[1], -1)
        a = u(n, n) * w
        b = u(n, n - 1) * pw
        e = ((a**2).sum() + (b**2).sum()) / 64 + 1e-12
        s2 = lam * e + noise
        q = 1 / np.float32(s2)
        # the change is scaled to rms 1; the prior size of a row then is a free common factor, it does not touch the solution's shape
        DG[n] = np.eye(k) + q * np.float64(1) * ((a[:, None] * (v @ v.T)) * a[None])
        RH[n] = q * (a[:, None] * (v @ Y)).astype(np.float64)
        DG[n - 1] = DG[n - 1] + q * ((b[:, None] * (pv @ pv.T)) * b[None])
        RH[n - 1] = RH[n - 1] + q * (b[:, None] * (pv @ Y))
        C[n] = (q * ((a[:, None] * (v @ pv.T)) * b[None])).astype(np.float64)
        pv, pw = v, w
    # forward
    for n in range(nb):
        if n > 0 and len(DG[n - 1]) and len(DG[n]):
            Z = np.linalg.solve(DG[n - 1], np.concatenate([C[n].T, RH[n - 1]], 1))
            K = Z[:, : C[n].shape[0]]
            F[n] = K
            RH[n] = RH[n] - C[n] @ Z[:, C[n].shape[0] :]
            DG[n] = DG[n] - C[n] @ K
    R = None
    for n in range(nb - 1, -1, -1):
        if len(DG[n]) == 0:
            R = np.zeros((0, RH[n].shape[1]))
            continue
        r = RH[n]
        if n + 1 < nb and C[n + 1] is not None and len(R):
            r = r - C[n + 1].T @ R
        R = np.linalg.solve(DG[n], r)
        q = idx[n]
        z = (
            (R * (WW[n] / np.maximum(LN[n], 1e-9) * np.maximum(t[q[:, 0]], 1e-3))[:, None])
            if (p1 or p2)
            else R / np.maximum(LN[n], 1e-9)[:, None]
        )
        out[q[:, 0], q[:, 1]] = z.reshape(len(q), mats, -1)
    return out
