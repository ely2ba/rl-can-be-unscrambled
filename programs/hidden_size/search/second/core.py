"""The search in Repair-30B, second program: its own reader. A module.

Written from the description of the first program; taken over are only the stored change per word (y..npz), the words' strengths and the
words of the responses. S = sparse matrix (responses x words) of pushes; reward A (responses x columns) -> foretold change X = S'A."""

import os

for v_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v_] = "1"
import numpy as np, ctypes, time, json, sys, torch

torch.set_num_threads(1)
WORK = os.environ.get("WORK", "work").rstrip("/") + "/"
OUT = WORK + "search_30b_second/out/"
os.makedirs(OUT, exist_ok=True)
BAG = WORK + "logs/own_%d_%03d.npz"
ARR = WORK + "search_30b/changes/"
V = 151936
LAST = {1: 200, 2: 130}
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "calculated"))
from library import compiled

lib = compiled("sums", os.path.dirname(os.path.abspath(__file__)))
P_ = ctypes.c_void_p


def ptr(a):
    return a.ctypes.data_as(P_)


class Step:
    pass


class Log:
    """all steps of a run: entries (answer, word, 1-p summed, times written) sorted by word, and the answers' marks and lengths"""

    def __init__(s, run, last=None, lo=1):
        s.run = run
        s.last = last or LAST[run]
        s.lo = lo
        s.st = {}
        seen = np.zeros(V, bool)
        s.trained = 0
        s.holders = np.zeros(V)
        for k in range(1, s.last + 1):
            f = BAG % (run, k)
            if not os.path.exists(f) or k < lo:
                s.st[k] = None
                continue
            z = np.load(f)
            w = z["w"]
            o = np.argsort(w, kind="stable")
            t = Step()
            t.k = k
            t.a = z["a"][o].copy()
            t.d = z["d"][o].astype(np.float32)
            t.n = z["n"][o].astype(np.uint16)
            w = w[o]
            cut = np.flatnonzero(np.diff(w)) + 1
            t.rp = np.r_[0, cut, len(w)].astype(np.int32)
            t.wid = w[t.rp[:-1]].copy()
            seen[t.wid] = True
            t.g = z["grp"].astype(np.int32)
            t.r = (z["score"] > 0.5).astype(float)
            t.L = z["nown"].astype(float)
            t.on = t.L > 0
            t.N = len(t.g)
            t.G = int(t.g.max()) + 1
            c = np.bincount(t.g, minlength=t.G)
            t.n8 = c[t.g]
            t.S = np.bincount(t.g, t.r, minlength=t.G)[t.g].astype(int)
            t.p = t.S / t.n8
            t.nturn = z["nturn"]
            t.ph = z["ph"]
            t.rlen = z["rlen"]
            t.plen = z["plen"]
            t.slp = z["slp"]
            t.hid = z["hid"]
            assert t.on[t.a].all()
            s.holders[t.wid] += np.diff(t.rp)
            s.trained += int(t.on.sum())
            s.st[k] = t
        s.words = np.flatnonzero(seen)
        s.R = len(s.words)
        at = np.full(V, -1, np.int32)
        at[s.words] = np.arange(s.R)
        s.at = at
        every = np.load(ARR + "rows.npy")
        s.inrows = np.searchsorted(every, s.words)
        assert (every[s.inrows] == s.words).all()
        for t in s.st.values():
            if t is not None:
                t.rid = at[t.wid].astype(np.int32)
        s.share = s.holders / s.trained

    def list_(s, lo=0.02, hi=0.8):
        return np.flatnonzero((s.share >= lo) & (s.share <= hi))

    def pushes(s, dose="d", divide=None, beta2=0.999, floor=0.03, u=4):
        """per step: every entry's push / usual size of the word's pushes, and usual size and rate of the words"""
        divide = (s.run == 1) if divide is None else divide
        f = beta2**u
        v = np.zeros(s.R)
        lam = np.zeros(s.R)
        m = 0.0
        for k in range(1, s.last + 1):
            v *= f
            lam *= f
            m = m * f + 1
            t = s.st[k]
            if t is None:
                continue
            x = (t.d if dose == "d" else t.n if dose == "n" else np.ones(len(t.a))).astype(float)
            if divide:
                x = x * (5000.0 / np.maximum(t.L, 1))[t.a]
            b = t.rp[:-1]
            v[t.rid] += np.add.reduceat(x * x, b)
            lam[t.rid] += np.add.reduceat(x, b)
            N = np.sqrt(v / m + floor**2)
            yield t, x / np.repeat(N[t.rid], np.diff(t.rp)), N, lam / m


def arrived(k, a, b, u=4, b1=0.9):
    rho = b1**u
    q = sum(b1**j for j in range(1, u + 1)) / u
    F = lambda j: 1 - q * rho**j if j >= 0 else 0.0
    return F(b - k) - F(a - k)


def presence(t, pos, m, dtype=np.float32):
    """answers x columns: does the answer hold the word? pos = column of every written word or -1"""
    P = np.zeros((t.N, m), dtype)
    j = pos[t.rid]
    z = np.flatnonzero(j >= 0)
    c = np.diff(t.rp)
    e = np.repeat(np.arange(len(j)), c)
    q = j[e]
    i = q >= 0
    P[t.a[i], q[i]] = 1
    return P


def center(P, t, first="all", divide=True, kappa=0.5):
    """pay minus the question's mean (first: over all / over the trained / not at all), then minus half of the question's length-weighted mean; untrained answers nothing"""
    P = np.ascontiguousarray(P, np.float32)
    on = t.on.astype(np.float32)
    w1 = {"all": np.ones(t.N, np.float32), "trained": on, None: np.zeros(t.N, np.float32)}[first]
    w2 = (np.where(t.on, 5000.0 if divide else t.L, 0.0)).astype(np.float32)
    lib.center(ptr(P), t.N, P.shape[1], ptr(t.g), t.G, ptr(w1), ptr(w2), ptr(on), ctypes.c_float(kappa))
    return P


def table(log, pay, m, a, b, X=None, weight=None, square=False, **model):
    """foretold change of every written word between the saves a and b for the pays pay(step) (already centred), m columns"""
    X = np.zeros((log.R, m), np.float32) if X is None else X
    for t, x, N, la in log.pushes(**model):
        T = arrived(t.k, a, b)
        if t.k > b:
            break
        if T < 1e-7:
            continue
        if weight is not None:
            T *= weight(t.k)
        A = pay(t)
        A = np.ascontiguousarray(A, np.float32)
        x = ((x * T) ** 2 if square else x * T).astype(np.float32)
        lib.step_add(len(t.rid), ptr(t.rp), ptr(t.rid), ptr(t.a), ptr(x), t.N, ptr(A), m, ptr(X))
    return X


# ---------------------------------------------------------------- base
def kinds(t):
    c = np.where(t.n8 == 8, np.where(t.r > 0.5, 7 + t.S, t.S), -1)
    return (c[:, None] == np.arange(16)).astype(float)


def loglen(t):
    l = np.log(np.maximum(t.L, 1))
    m = np.bincount(t.g, l * t.on, minlength=t.G) / np.maximum(np.bincount(t.g, t.on, minlength=t.G), 1)
    return np.where(t.on, l - m[t.g], 0.0)


def claimed(t, run):
    return t.r - t.p if run == 1 else t.r * (t.p < 0.72)


def rulepay(t, run, R=None):
    """what the run really paid: run 1 (R - mean) / spread, only questions with 1 to 7 right; run 2 right answers up to 5 of 8: 8 / number right"""
    if run == 1:
        R = t.r if R is None else R
        m = np.bincount(t.g, R, minlength=t.G) / np.bincount(t.g, minlength=t.G)
        q = np.bincount(t.g, R * R, minlength=t.G) / np.bincount(t.g, minlength=t.G)
        sd = np.sqrt(np.maximum(q - m * m, 1e-12))
        return np.where((t.S > 0) & (t.S < t.n8), (R - m[t.g]) / sd[t.g], 0.0)
    return t.r * (t.p < 0.72) / np.maximum(t.p, 1e-9)


def half(A, t, run, kappa=0.5, divide=None):
    """trained answers only, minus half of the question's length-weighted mean (float64)"""
    A = np.where(t.on[:, None], A, 0.0)
    divide = (run == 1) if divide is None else divide
    w = np.where(t.on, 1.0 if divide else t.L, 0.0)
    M = np.zeros((t.G, A.shape[1]))
    np.add.at(M, t.g, A * w[:, None])
    W = np.bincount(t.g, w, minlength=t.G)
    return A - kappa * (M / np.maximum(W, 1e-9)[:, None])[t.g] * t.on[:, None]


def base(log, a, b, more=None, back=10, mask=None, scale=1.0, **model):
    """columns of the base (16 kinds, length, three sinking columns), claimed pay, expected squared push, number of writers from ten steps before a on. more(step): further columns"""
    run = log.run
    nm = 0 if more is None else more(next(t for t in log.st.values() if t is not None)).shape[1]
    B = np.zeros((log.R, 18 + nm))
    C = np.zeros((log.R, 3))
    e2 = np.zeros(log.R)
    wr = np.zeros(log.R)
    for t, x, N, la in log.pushes(**model):
        T = arrived(t.k, a, b)
        if t.k > b:
            break
        if t.k > max(a - back, 0):
            wr[t.rid] += np.diff(t.rp)
        if T < 1e-9:
            continue
        A = np.c_[kinds(t), loglen(t), claimed(t, run)]
        A = A if more is None else np.c_[A, more(t)]
        A = half(A, t, run, divide=model.get("divide"))
        if mask is not None:
            x = x * mask[t.k][t.a]
        A = np.ascontiguousarray(A)
        x = np.ascontiguousarray(x * T * scale)
        lib.step_add_d(len(t.rid), ptr(t.rp), ptr(t.rid), ptr(t.a), ptr(x), ptr(A), A.shape[1], ptr(B))
        C += T * np.stack([0.05 / N, la / N, np.minimum(la, 0.05) / N], 1)
        e2[t.rid] += np.add.reduceat(x * x, t.rp[:-1])
    return dict(kind=B[:, :16], length=B[:, 16:17], claim=B[:, 17], more=B[:, 18:], sink=C, e2=e2, writers=wr)


def wls(X, y, w):
    M = (X * w[:, None]).T @ X
    d = np.sqrt(np.maximum(np.diag(M), 1e-30))
    return np.linalg.solve(M / d[:, None] / d + 1e-9 * np.eye(len(d)), (X.T @ (w * y)) / d) / d


def parts3(F, t, w):
    """three non-negative parts of the variance by least squares (all subsets tried)"""
    best = None
    M = (F * w[:, None]).T @ F
    q = F.T @ (w * t)
    tt = (w * t * t).sum()
    for s in range(1, 8):
        j = [i for i in range(3) if s >> i & 1]
        D = np.sqrt(np.diag(M)[j]) + 1e-300
        b = np.linalg.solve(M[np.ix_(j, j)] / D[:, None] / D + 1e-9 * np.eye(len(j)), q[j] / D) / D
        if (b < 0).any():
            continue
        e = tt - 2 * b @ q[j] + b @ M[np.ix_(j, j)] @ b
        if best is None or e < best[0]:
            o = np.zeros(3)
            o[j] = b
            best = (e, o)
    return best[1]


def robust(X, y, sd, e2, rounds=6, cut=3.0):
    """weights: 1 / (c1 reading error^2 + c2 expected squared push + c3 fitted^2), rows beyond 3 sigma less"""
    w = 1 / (sd**2 + np.median((y - np.median(y)) ** 2))
    for _ in range(rounds):
        f = X @ wls(X, y, w)
        r = y - f
        F = np.stack([sd**2, e2, f**2], 1)
        v = np.full(len(y), np.median(r * r) / 0.455)
        for _ in range(4):
            c = parts3(F, np.minimum(r * r, 9 * v), 1 / v**2)
            v = F @ c
            v = np.maximum(v, 1e-3 * np.median(v))
        w = np.minimum(1.0, cut / np.maximum(np.abs(r) / np.sqrt(v), 1e-9)) / v
    return w, c


class Pair:
    """a pair of saves: rows, change, base, weights, one success"""

    def __init__(s, log, a, b, B=None, extra=None, drop=None, **kw):
        s.a, s.b, s.run = a, b, log.run
        z = np.load(ARR + "y%d_%03d_%03d.npz" % (log.run, a, b))
        y = z["y"][log.inrows].astype(float)
        sd = z["sd"][log.inrows].astype(float)
        s.B = base(log, a, b, **kw) if B is None else B
        q = (s.B["writers"] > 0) & (sd > 0) & (s.B["e2"] > 0)
        if drop is not None:
            q[drop] = False
        s.q = np.flatnonzero(q)
        s.sd = sd[s.q]
        s.y = y[s.q]
        K = s.B["kind"][s.q]
        use = (np.abs(K) > 1e-12).sum(0) > 20
        s.X0 = (
            np.c_[K[:, use], s.B["length"][s.q], s.B["sink"][s.q], s.B["more"][s.q]]
            if extra is None
            else np.c_[K[:, use], s.B["length"][s.q], s.B["sink"][s.q], s.B["more"][s.q], extra[s.q]]
        )
        s.use = use
        s.e2 = s.B["e2"][s.q]
        s.fit(s.y)
        s.y *= np.sign(s.un)
        s.fit(s.y)

    def fit(s, y):
        s.w, s.parts = robust(s.X0, y, s.sd, s.e2)
        s.un = s.ruler(y)
        s.r = y - s.X0 @ wls(s.X0, y, s.w)

    def ruler(s, y, w=None):
        """how much one success moves a word: weight of the claimed pay beside length and sinking"""
        w = s.w if w is None else w
        return wls(np.c_[s.B["claim"][s.q], s.B["length"][s.q], s.B["sink"][s.q]], y, w)[0]


def weighted(X, p, rows=None):
    """suspects: rows of the pair, base taken off, times root of the weight (in place where possible)"""
    X = X[p.q] if rows is None else X
    sw = np.sqrt(p.w).astype(np.float32)
    X0 = p.X0 * np.sqrt(p.w)[:, None]
    M = X0.T @ X0
    d = np.sqrt(np.diag(M))
    Mi = np.linalg.inv(M / d[:, None] / d + 1e-9 * np.eye(len(d))) / d[:, None] / d
    X *= sw[:, None]
    K = (Mi @ (X0.T.astype(np.float32) @ X).astype(float)).astype(np.float32)
    X0 = X0.astype(np.float32)
    for i in range(0, len(X), 4000):
        X[i : i + 4000] -= X0[i : i + 4000] @ K
    return X


def gram(Z, s2=None):
    n = Z.shape[1]
    G = np.zeros((n, n))
    for i in range(0, len(Z), 8000):
        z = Z[i : i + 8000] if s2 is None else Z[i : i + 8000] * np.sqrt(s2[i : i + 8000]).astype(np.float32)[:, None]
        G += z.T @ z
    return G


GRID = np.geomspace(1e-6, 1, 61)


class Search:
    """all suspects at once: the asked one free, the others small and random; size of the others by likelihood (climbing on a grid from a first guess)"""

    def __init__(s, G, b, un, t2=None, guess=None):
        s.b = np.asarray(b, float)
        s.un = un
        s.n = len(s.b)
        G = torch.from_numpy(G) if isinstance(G, np.ndarray) else G
        bt = torch.from_numpy(s.b)
        dg = G.diagonal().clone()
        memo = {}

        def fac(t):
            G.diagonal().copy_(dg + 1 / t)
            return torch.linalg.cholesky(G)

        def like(i):
            if i not in memo:
                t = GRID[i] * un**2
                L = fac(t)
                y = torch.linalg.solve_triangular(L, bt[:, None], upper=False)
                memo[i] = float(-0.5 * (s.n * np.log(t) + 2 * L.diagonal().log().sum()) + 0.5 * (y * y).sum())
            return memo[i]

        if t2 is None:
            i = int(np.argmin(np.abs(np.log(GRID) - np.log(guess or 5e-5))))
            d = 1 if i + 1 < len(GRID) and like(i + 1) > like(i) else -1 if i > 0 and like(i - 1) > like(i) else 0
            if d:  # doubling steps as long as it climbs, then halving steps around the best point
                h = 1
                while True:
                    j = min(max(i + d * h, 0), len(GRID) - 1)
                    if j != i and like(j) > like(i):
                        i = j
                        h *= 2
                        continue
                    break
                h = max(h // 2, 1)
                while h >= 1:
                    c = [j for j in (i - h, i + h) if 0 <= j < len(GRID)]
                    b_ = max(c, key=like)
                    if like(b_) > like(i):
                        i = b_
                    else:
                        h //= 2
            t2 = GRID[i] * un**2
        s.t2 = t2
        s.A = torch.cholesky_inverse(fac(t2))
        G.diagonal().copy_(dg)
        s.d = s.A.diagonal().numpy().copy()
        s.k = 1 - s.d / t2
        s.k[dg.numpy() <= 1e-12] = np.nan

    def z(s, b):
        x = (s.A @ torch.from_numpy(np.asarray(b, float))).numpy()
        return np.nan_to_num(x / (np.sqrt(s.d * s.k) if x.ndim == 1 else np.sqrt(s.d * s.k)[:, None]))

    def c(s, b):
        x = (s.A @ torch.from_numpy(np.asarray(b, float))).numpy()
        return x / (s.k if x.ndim == 1 else s.k[:, None]) / s.un


def strengths(run, log):
    return np.load(ARR + "gains_%d.npy" % run)[log.inrows]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    m = (p + z * z / 2 / n) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return m - h, m + h


def show(k, n):
    a, b = wilson(k, n)
    return "%.3f (%.2f to %.2f)" % (k / n, a, b)


_tok = None


def word(w):
    global _tok
    if _tok is None:
        from tokenizers import Tokenizer

        _tok = Tokenizer.from_file(WORK + "repair_30b/tokenizer.json")
    return _tok.decode([int(w)])


def mem():
    return "mem %.2f GB" % (int(open("/proc/self/statm").read().split()[1]) * 4096 / 1e9)
