"""The reader without a log. Same products, draws and pushes as the paper's program (plan20/final), but the input side is found from the run's own texts and changes alone, and the unit from the trainer's rule."""
import os, random, sys
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import numpy as np
H = "/tmp/claude-0/s/625040582971/scratchpad/plan87/weights/"; O = "/tmp/claude-0/s/625040582971/scratchpad/plan20/final/out/"


def drawn(n=64, inner=16, each=8, seed=42):
    """how much every response counts in the change of a round (the trainer's dice, 8 draws an update, two updates of a fresh Adam)"""
    random.seed(seed); steps = inner // each; w = [sum(.1 * .9 ** (m - k) / (1 - .9 ** m) for m in range(k, steps + 1)) for k in range(1, steps + 1)]; out = np.zeros(n)
    for s in range(inner): i = list(range(n)); random.shuffle(i); out[i[0]] += w[s // each]
    return out


W = drawn(); ON = np.flatnonzero(W)


class Data:
    """rounds with 64 responses of one run. Holds no score: log() must be asked for it."""
    def __init__(s, run, last=None, file=None, columns=slice(None), w=None):
        z = np.load(O + run + ".npz"); t = np.load(H + f"out/text_{run}.npz"); s.run, s.last, w = run, last or {"v4": 19, "v5": 7, "v7": 41, "v8": 43}[run], W if w is None else w; s.n = 64 * s.last; i = slice(0, s.n)
        assert (z["round"][i] == np.repeat(np.arange(1, s.last + 1), 64)).all() and (z["place"][i] == np.tile(np.arange(64), s.last)).all()
        s.prompt = z["prompt"][i]; s.names = z["prompt_names"]; s.flag = z["flag"][i].astype(float); s.long, s.cut, s.empty = t["length"][i], t["cut"][i], t["empty"][i]; s.chars, s.features = t["chars"][i], t["features"][i]
        g = np.empty(s.n, int); k = 0
        for r in range(s.last): u = np.unique(s.prompt[64 * r:64 * r + 64], return_inverse=True)[1]; g[64 * r:64 * r + 64] = k + u; k += u.max() + 1
        s.g, s.G = g, k; assert (np.bincount(g) == 8).all(); s.name = np.empty(k, s.names.dtype); s.name[g] = s.names[s.prompt]; s.w = w; s.on = np.flatnonzero(w); p = np.load(file or O + f"P_{run}_{run}.npz"); s.K, s.P, s.S = {}, {}, {}
        for r in range(1, s.last + 1):
            K = p[f"K_{r}"]; K = K[0, :, 0] if K.ndim == 4 else K; P = p[f"P_{r}"]; P = P[0] if P.ndim == 3 else P; K = K[np.ix_(s.on, s.on)].astype(float); s.K[r], s.P[r], s.S[r] = (K + K.T) / 2, P[s.on][:, columns].astype(float), p[f"S_{r}"][columns][:, columns].astype(float)

    def centre(s, x):
        """minus the mean of the prompt's eight responses"""
        x = np.asarray(x, float); m = np.zeros((s.G,) + x.shape[1:]); np.add.at(m, s.g, x); return x - (m / 8)[s.g]

    def spread(s, s0, fine):
        """spread of a prompt's rewards: the grader's usual spread and what the fines add"""
        c = s.centre(fine); return np.sqrt(s0 ** 2 + np.bincount(s.g, c ** 2) / 7)[s.g]

    def at(s, r): return 64 * (r - 1) + s.on

    def log(s):
        """the only door to the scores"""
        z = np.load(O + s.run + ".npz"); return {k: z[k][:s.n].astype(float) for k in ("reward", "win", "advantage", "std", "penalty", "length_penalty", "trunc", "empty")}


class Seen:
    """a window of rounds, whitened: Y[r] (trained responses x columns) = A[r] a h' + noise of size sigma; A = L' W, K = L L'"""
    def __init__(s, d, rounds, ridge=.01):
        s.d, s.rounds = d, list(rounds); S = sum(d.S[r] for r in s.rounds) / len(s.rounds); m = S + ridge * np.trace(S) / len(S) * np.eye(len(S)); e, v = np.linalg.eigh(m); s.R = (v / np.sqrt(e / 8192)) @ v.T; s.Y, s.A = {}, {}
        for r in s.rounds: L = np.linalg.cholesky(d.K[r] + 1e-9 * np.trace(d.K[r]) / 14 * np.eye(len(d.on))); s.Y[r] = np.linalg.solve(L, d.P[r]) @ s.R; s.A[r] = L.T * d.w[d.on]

    def direction(s, mean, var, rounds, tries=60, start=None):
        """maximum likelihood for h, the rewards integrated out: a ~ normal(mean, var). Sign: the mean (fines) has to come out right"""
        Y, m, g = [], [], []
        for r in rounds:
            i = s.d.at(r); A = s.A[r]; e, u = np.linalg.eigh((A * var[i]) @ A.T); Y.append(u.T @ s.Y[r]); m.append(u.T @ (A @ mean[i])); g.append(np.maximum(e, 1e-9 * e[-1]))
        Y, m, g = np.concatenate(Y), np.concatenate(m), np.concatenate(g); q = Y * np.sqrt(g / g.mean())[:, None]
        if start is None: x = np.linalg.svd(q, full_matrices=False)[2][0]; k = (x @ (Y.T @ m)); x = x * (1 if k >= 0 else -1); start = x * np.sqrt(max((np.linalg.norm(q @ x) ** 2 / (q ** 2).sum() * Y.shape[1] - 1), .1) / g.mean())
        best = None
        for sign in (1, -1):
            h, v = sign * start, float((Y ** 2).mean())
            for _ in range(tries): p = 1 / g + h @ h / v; u = (m / g + Y @ h / v) / p; h = u @ Y / (u @ u + (1 / p).sum()); v = float((((Y - np.outer(u, h)) ** 2).sum() + (h @ h) * (1 / p).sum()) / Y.size)
            t = h @ h / v; res = ((Y - np.outer(m, h)) ** 2).sum() / v; fit = -.5 * (Y.size * np.log(v) + np.log1p(g * t).sum() + res - (g / (1 + g * t) * ((Y - np.outer(m, h)) @ h) ** 2 / v ** 2).sum())
            if best is None or fit > best[0]: best = (fit, h, v, best[0] if best else None, sign)
            other = fit
        return best[1], np.sqrt(best[2]), best[0] - min(best[0], other) if best[3] is None else best[0] - best[3]

    def lines(s, mean, var):
        """for every round the change seen along the input side that the OTHER rounds give: y[r] in units of the noise"""
        h, v, sure = s.direction(mean, var, s.rounds); s.h, s.v, s.sure = h, v, sure; s.y = {}
        for r in s.rounds:
            x, _, _ = s.direction(mean, var, [q for q in s.rounds if q != r], 25, start=h); x = x if x @ h > 0 else -x; s.y[r] = s.Y[r] @ x / np.linalg.norm(x) / v
        return s


def fit(parts, X, mean, var, kappa=None, steps=81):
    """parts: Seen windows; X: [responses, k] for each; mean, var of the rest for each. y = kappa A (mean + X b + rest) + noise 1. -> b, its covariance, kappa (maximum likelihood if not given, one for all parts)"""
    usual = np.sqrt(np.mean([np.trace(s.A[r].T @ s.A[r]) / 8 for s in parts for r in s.rounds])); grid = np.exp(np.linspace(np.log(.3), np.log(30), steps)) / usual                        # signal of a usual response against the noise
    def solve(k):
        N, B, one = 0, 0, 0.
        for s, x, m, v in parts:
            for r in s.rounds:
                i = s.d.at(r); M = k * s.A[r]; C = (M * v[i]) @ M.T + np.eye(len(i)); y = s.y[r] - M @ m[i]; F = M @ x[i]; Ci = np.linalg.inv(C); N = N + F.T @ Ci @ F; B = B + F.T @ Ci @ y; one += y @ Ci @ y + np.linalg.slogdet(C)[1]
        N = np.linalg.pinv(N, rcond=1e-10, hermitian=True) if N.size else N; b = N @ B; return b, N, -.5 * (one - B @ b)
    parts = [(p, x, m, v) for p, x, m, v in zip(parts, X, mean, var)]
    if kappa is None:
        f = [solve(k)[2] for k in grid]; j = int(np.clip(np.argmax(f), 1, len(grid) - 2)); a, b, c = f[j - 1:j + 2]; t = .5 * (a - c) / (a - 2 * b + c); kappa = float(np.exp(np.log(grid[j]) + t * np.log(grid[1] / grid[0])))
    return *solve(kappa)[:2], kappa
