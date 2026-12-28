"""The reward rule straight from the change between checkpoints, no single responses in between. A module.

y_n = change n (cleaned, scaled to rms 1), pressed together with the direction c learned on the other half: 5120 numbers.
y_n = sum_f beta_f s_nf + noise, s_nf = sum_i u_ni / T F_if v_i (F = feature, centred inside the prompt). Noise: white + every
response's own deviation (the same covariance as in the reader). Generalised least squares."""

from lib import *
from score import center


def feats(cols, grp, use):
    """cols: list of [steps,64] arrays -> [steps,64,F] centred inside each problem over the answers with loss, 0 elsewhere"""
    S = use.shape[0]
    F = np.zeros((S, 64, len(cols)))
    for s in range(S):
        if use[s].sum() < 2:
            continue
        F[s][use[s]] = center(np.stack([c[s] for c in cols], 1), grp[s], use[s])
    return F


def rule(xiter, saves, lr, V, s0, use, F, c, half_of, lam, T, scale):
    """c: [2][mats,32], c[h] learned on half h. half_of[n]: half of stretch n (its own answers). Returns per stretch the normal equations (A_n [F,F], b_n [F], y'C^-1 y)"""
    W = weights(saves, lr)
    rho, U = cut(W, saves)
    nb = len(saves) - 1
    t = T / np.median(T[T > 0])
    N = []
    pv = None
    idx = [
        np.array([(s - s0, j) for s in range(max(saves[n], s0), saves[n + 1]) for j in np.flatnonzero(use[s - s0])], int).reshape(-1, 2)
        for n in range(nb)
    ]
    med = None

    def rowsof(n):
        q = idx[n]
        return np.array(V[q[:, 0], q[:, 1]], np.float32) * scale

    med = np.median(np.concatenate([np.linalg.norm(rowsof(n), axis=1) for n in range(nb) if len(idx[n])]))
    for n, X in xiter:
        q = idx[n]
        v = rowsof(n) / med / np.maximum(t[q[:, 0]], 1e-3)[:, None].astype(np.float32)
        f = F[q[:, 0], q[:, 1]]
        if n == 0:
            pv, pf, pq = v, f, q
            continue
        r = np.sqrt((X.astype(np.float64) ** 2).mean((1, 2)))
        if not r.min() > 0 or len(q) == 0:
            pv, pf, pq = v, f, q
            continue
        w = c[1 - half_of[n]]
        y = np.einsum("mdr,mr->d", X / r[:, None, None], w).astype(np.float64)
        y /= np.linalg.norm(w)
        a = U[n][q[:, 0] + s0].astype(np.float32)
        b = U[n][pq[:, 0] + s0].astype(np.float32)
        A = np.concatenate([v * a[:, None], pv * b[:, None]])
        f2 = np.concatenate([f, pf])
        S = (A.T @ f2.astype(np.float32)).astype(np.float64) / r.mean()
        e = (A**2).sum() / 64 + 1e-12
        s2 = lam * e
        K = A @ A.T
        K[np.diag_indices(len(K))] += np.float32(s2)
        Z = np.concatenate([S, y[:, None]], 1)
        AZ = A @ Z.astype(np.float32)
        CZ = Z - (A.T @ np.linalg.solve(K, AZ))
        M = Z.T @ CZ
        N.append((n, M[:-1, :-1], M[:-1, -1], M[-1, -1]))
        pv, pf, pq = v, f, q
    return N


def fit(N, base=0, to=4.0, ridge=0):
    A = sum(x[1] for x in N)
    b = sum(x[2] for x in N)
    B = np.linalg.solve(A + ridge * np.trace(A) / len(A) * np.eye(len(A)), b)
    return B * to / B[base]


def table(N, names, base=0, to=4.0, sel=None, boot=0, seed=1):
    """estimate, jackknife error over stretches"""
    k = [i for i in range(len(N[0][2])) if sel is None or i in sel]
    q = [(x[0], x[1][np.ix_(k, k)], x[2][k], x[3]) for x in N]
    bs = k.index(base)
    e = fit(q, bs, to)
    J = np.array([fit(q[:i] + q[i + 1 :], bs, to) for i in range(len(q))])
    se = np.sqrt((len(q) - 1) / len(q) * ((J - J.mean(0)) ** 2).sum(0))
    return "; ".join(f"{names[i]} {e[j]:+.2f} ({e[j] - 1.96 * se[j]:+.2f} to {e[j] + 1.96 * se[j]:+.2f})" for j, i in enumerate(k)), e, se
