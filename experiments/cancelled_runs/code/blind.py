"""The final reader without a log (afterwards.txt). Needs texts, marks, draws, changes and the published fines; no score."""
from reader import *


def posterior(d, rounds, A, y, k, mean, var):
    """best guess of what every trained response got: the fines + what the change adds"""
    out = np.zeros(d.n)
    for r in rounds: j = d.at(r); M = k * A[r]; out[j] = mean[j] + var[j] * (M.T @ np.linalg.solve((M * var[j]) @ M.T + np.eye(len(j)), y[r] - M @ mean[j]))
    return out


class Blind:
    def __init__(s, d, rounds, s0, k=4, passes=3, ridge1=10., ridge2=1.):
        """s0: usual spread of the grader's score inside a prompt, in points"""
        s.d, s.rounds, s.s0 = d, list(rounds), s0; s.fine = d.long + d.cut + d.empty; s.prior(s0); q = Seen(d, s.rounds, ridge1); s.A = q.A; W_ = {}
        for r in s.rounds: i = d.at(r); e, u = np.linalg.eigh((s.A[r] * s.var[i]) @ s.A[r].T); g = np.maximum(e, 0); W_[r] = (u.T @ q.Y[r]) * np.sqrt(g / g.mean())[:, None]
        s.y, noise = {}, np.sqrt(sum((q.Y[x] ** 2).sum() for x in s.rounds) / sum(q.Y[x].size for x in s.rounds)); C = sum(W_[x].T @ W_[x] for x in s.rounds); T = {x: q.Y[x].T @ (s.A[x] @ s.mean[d.at(x)]) for x in s.rounds}; G = {x: q.Y[x].T @ q.Y[x] for x in s.rounds}; GG, TT = sum(G.values()), sum(T.values())
        x = np.random.default_rng(0).normal(size=(len(C), k + 8)); x = np.linalg.qr(np.linalg.matrix_power(C / np.trace(C), 8) @ x)[0]
        for r in s.rounds:                                                                     # 1. strongest directions, 2. the side of the fines among them, both on the other rounds
            m, v = C - W_[r].T @ W_[r], x
            for _ in range(12): v = np.linalg.qr(m @ v)[0]
            e, u = np.linalg.eigh(v.T @ m @ v); V = v @ u[:, ::-1][:, :k]; h = V @ np.linalg.solve(V.T @ (GG - G[r]) @ V, V.T @ (TT - T[r])); s.y[r] = q.Y[r] @ h / np.linalg.norm(h) / noise
        s.unit(); s.side = {}; back = np.linalg.inv(q.R); Z = {r: q.Y[r] @ back for r in s.rounds}; S = sum(d.S[r] for r in s.rounds) / 8192; n = len(s.rounds)
        for _ in range(passes - 1):                                                            # 3. the paper's formula, own readings for the log
            post = posterior(d, s.rounds, s.A, s.y, s.k, s.mean, s.var); t = {r: Z[r].T @ (s.A[r] @ post[d.at(r)]) for r in s.rounds}; TT = sum(t.values()); y = {}
            for r in s.rounds: m = (S - d.S[r] / 8192) / (n - 1); c = np.linalg.solve(m + ridge2 * np.trace(m) / len(m) * np.eye(len(m)), TT - t[r]); s.side[r] = c = c / np.sqrt(c @ d.S[r] @ c / 8192); y[r] = Z[r] @ c
            s.y = y; s.unit()

    def prior(s, s0):
        """before the change is seen: the fines as mean, the trainer's z-scores (variance 7/8) as scatter"""
        s.sd = s.d.spread(s0, s.fine); s.mean, s.var = s.d.centre(s.fine) / s.sd, 7 / 8 * (s0 / s.sd) ** 2

    def unit(s): s.k = fit([s], [np.zeros((s.d.n, 0))], [s.mean], [s.var])[2]


class Scaled:
    """a window with its unit put in: y = A (rewards in spreads) + noise 1"""
    def __init__(s, p, k): s.d, s.rounds, s.y, s.A = p.d, p.rounds, p.y, {r: k * p.A[r] for r in p.rounds}


def part(p, rounds, y=None):
    q = object.__new__(Blind); q.__dict__ = dict(p.__dict__); q.rounds = [r for r in p.rounds if r in rounds]; q.y = p.y if y is None else y; return q


def design(p, columns, free, spreads):
    d = p.d; X = d.centre(np.column_stack(columns)); X = X if spreads else X / p.sd[:, None]
    if free: X = np.c_[X, d.centre(d.long) / p.sd]
    return X, d.centre(d.cut + d.empty + (0 if free else d.long)) / p.sd


def gap(parts, factor, columns=lambda d: [d.flag], free=True, spreads=False, total=False):
    """how much more the responses with a property got, beside a free fine for long reasoning. In points (spread s0) or in spreads. total: with the fines left in. -> coefficients, covariance"""
    X, m, v, sc = [], [], [], []
    for p, f in zip(parts, factor): x, mean = design(p, columns(p.d), free and not total, spreads); X.append(x); m.append(0 * mean if total else mean); v.append(p.var / f ** 2); sc.append(Scaled(p, p.k * f))
    return fit(sc, X, m, v, 1.)[:2]


def factor_of(p, a):
    """twins only: one logged spread reads as ... in the run's own unit"""
    return fit([Scaled(p, p.k)], [a[:, None]], [np.zeros(p.d.n)], [p.var], 1.)[0][0]


def errorless(p, f, a):
    """the same window with the change that the logged advantages would have made without any error"""
    return part(p, p.rounds, {r: p.k * f * p.A[r] @ a[p.d.at(r)] for r in p.rounds})


def boot(parts, factor, tries=2000, seed=0, **how):
    """prompts drawn again (same text = one unit), by their shares of the least-squares equations -> [tries, coefficients]"""
    rows = {}; how = dict(columns=lambda d: [d.flag], free=True, spreads=False, total=False) | how; dice = np.random.default_rng(seed)
    for p, f in zip(parts, factor):
        d = p.d; X, m = design(p, how["columns"](d), how["free"] and not how["total"], how["spreads"]); m = 0 * m if how["total"] else m
        for r in p.rounds:
            j = d.at(r); M = p.k * f * p.A[r]; Ci = np.linalg.inv((M * (p.var[j] / f ** 2)) @ M.T + np.eye(len(j))); G = M.T @ Ci @ M; q = M.T @ Ci @ (p.y[r] - M @ m[j])
            for g in np.unique(d.g[j]): u = d.g[j] == g; o = rows.setdefault(str(d.name[g]), [0, 0]); o[0] = o[0] + X[j][u].T @ (G[u] @ X[j]); o[1] = o[1] + X[j][u].T @ q[u]
    N, B = (np.array([v[k] for v in rows.values()]) for k in (0, 1)); out = []
    for _ in range(tries): i = dice.integers(len(N), size=len(N)); out.append(np.linalg.pinv(N[i].sum(0), rcond=1e-10, hermitian=True) @ B[i].sum(0))
    return np.array(out)


def tenths(n, m=10):
    """rounds left out together, as in the paper: every m-th"""
    return [[i for i in range(n) if i % m != k] for k in range(min(m, n))]


def jack(parts): parts = np.asarray(parts); m = len(parts); return np.sqrt((m - 1) / m * ((parts - parts.mean(0)) ** 2).sum(0))
