"""The search in Repair-32B, first program: its reader. A module.

Texts and logged marks from the small store (cache.py), change of the rows from repair_32b/head_<step>.npz (24 stored directions). S =
sparse table (trained responses x words) of pushes; a reward A (responses x columns) gives the foretold change X = S'A."""

import os

for v_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v_] = "1"
import numpy as np, ctypes, time, json, sys, torch

torch.set_num_threads(1)
O = os.environ.get("WORK", "work").rstrip("/") + "/search_32b/"
os.makedirs(O, exist_ok=True)
RD = os.environ.get("WORK", "work").rstrip("/") + "/repair_32b/"
V = 151936
ORD = 151643
LAST = 179
SAVES = list(range(9, 180, 10))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "calculated"))
from library import compiled

lib = compiled("sums_repair32b", os.path.dirname(os.path.abspath(__file__)))
P_ = ctypes.c_void_p


def ptr(a):
    return a.ctypes.data_as(P_)


def mem():
    return "mem %.2f GB, free %.1f GB" % (
        int(open("/proc/self/statm").read().split()[1]) * 4096 / 1e9,
        int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 1e6,
    )


class Step:
    pass


class Log:
    """steps 1..179 of the run; rows = ordinary words that a trained answer wrote at least once"""

    def __init__(s, known=None, only_steps=None):
        z = np.load(O + "ans.npz")
        s.ans = {k: z[k] for k in z.files}
        c = np.load(O + "c_w.npz")
        s.off, s.wn, s.w, s.rp = (c[k] for k in ("off", "wn", "w", "rp"))
        s.a = np.memmap(O + "c_a.bin", np.uint16, "r")
        s.d = np.memmap(O + "c_d.bin", np.float16, "r")
        s.known = known
        s.st = {}
        s.trained = ~s.ans["cut"]
        s.holders = np.zeros(V)
        for k in range(1, LAST + 1):
            t = s.step(k)
            on = t.on[t.a]
            s.holders[t.w] += np.add.reduceat(on.astype(np.int64), t.rp[:-1])
        s.words = np.flatnonzero(s.holders > 0)
        s.R = len(s.words)
        s.at = np.full(V, -1, np.int32)
        s.at[s.words] = np.arange(s.R)
        s.nt = int(s.trained.sum())
        s.share = s.holders / s.nt

    def step(s, k):
        t = Step()
        t.k = k
        i = slice(512 * (k - 1), 512 * k)
        A = s.ans
        t.N = 512
        t.G = 64
        t.g = (np.arange(512) // 8).astype(np.int32)
        t.r = A["mark"][i]
        t.cut = A["cut"][i]
        t.on = ~t.cut
        t.S = A["S"][i]
        t.p = t.S / 8
        t.L = A["ntrain"][i]
        t.turns = A["turns"][i]
        t.sp = A["sumpush"][i]
        t.U = 8 * k + t.g // 8
        e = slice(s.off[k - 1], s.off[k])
        t.a = np.asarray(s.a[e])
        t.e = e
        j = slice(s.wn[k - 1], s.wn[k])
        t.w = s.w[j]
        t.rp = s.rp[s.wn[k - 1] + k - 1 : s.wn[k] + k]
        return t

    def dose(s, t):
        return np.asarray(s.d[t.e]).astype(np.float32)

    def list_(s, lo=0.02, hi=0.8):
        return np.flatnonzero((s.share >= lo) & (s.share <= hi))


def arrived(U, a, b):
    """part of a push made in update U that lies between the saves after steps a and b (Adam .9, 8 updates a step)"""
    A, E = 8 * (a + 1), 8 * b + 7
    m = np.maximum(U, A)
    return np.where(U <= E, 0.9 ** (m - U) - 0.9 ** (E - U + 1.0), 0.0)


def claimed(t):
    return t.r - t.p


def loglen(t):
    l = np.log(np.maximum(t.L, 1))
    m = np.bincount(t.g, l * t.on, minlength=t.G) / np.maximum(np.bincount(t.g, t.on, minlength=t.G), 1)
    return np.where(t.on, l - m[t.g], 0.0)


def kinds(t):
    c = np.where(t.r > 0.5, 7 + t.S, t.S)
    return (c[:, None] == np.arange(16)).astype(np.float32)


F8 = 0.999**8


class Norm:
    """usual size of a word's pushes at every step (rows x steps): running mean, decay .999 per update, of the squared pushes of a step; how = 'texts' or 'pay' (claimed pay squared). use: answers whose texts are known, scale: 1 / their share"""

    def __init__(s, log, how="texts", floor=0.03, use=None, scale=1.0):
        s.how, s.floor = how, floor
        R = log.R
        s.N = np.zeros((LAST + 1, R), np.float32)
        s.rate = np.zeros((LAST + 1, R), np.float32)
        v = np.zeros(R)
        l = np.zeros(R)
        m = 0.0
        for k in range(1, LAST + 1):
            t = log.step(k)
            v *= F8
            l *= F8
            m = m * F8 + 1
            d = log.dose(t).astype(np.float64)
            q = np.where(t.on, 1.0, 0.0) if use is None else np.where(t.on & use[512 * (k - 1) : 512 * k], 1.0, 0.0)
            q2 = q * (claimed(t) ** 2 if how == "pay" else 1.0)
            i = log.at[t.w]
            z = i >= 0
            b = t.rp[:-1]
            v[i[z]] += scale * np.add.reduceat(d * d * q2[t.a], b)[z]
            l[i[z]] += scale * np.add.reduceat(d * q[t.a], b)[z]
            s.N[k] = np.sqrt(v / m + floor**2)
            s.rate[k] = l / m


def center(P, t, kappa=0.5, on=None, w1=None, L=None):
    """minus the question's plain mean over all 8 (w1: other weights; None = all alike, False = none), nothing for untrained answers, minus kappa x length-weighted mean over the trained"""
    P = np.ascontiguousarray(P, np.float32)
    on = (t.on if on is None else on).astype(np.float32)
    w1 = np.zeros(t.N, np.float32) if w1 is False else np.ones(t.N, np.float32) if w1 is None else w1.astype(np.float32)
    w2 = (t.L * on).astype(np.float32)
    lib.center(ptr(P), t.N, P.shape[1], ptr(t.g), t.G, ptr(w1), ptr(w2), ptr(on), ctypes.c_float(kappa))
    return P


def table(log, pay, m, a, b, nm, rows=None, X=None, only=None, weight=None, square=False, entry=None):
    """foretold change of the rows (default: all) between saves a and b for the already centred pays pay(step) -> answers x m. weight(t): factor per answer; square: sum of squared pushes; entry: words -> row, other than log.at"""
    n = log.R if rows is None else len(rows)
    at = log.at if rows is None else np.full(V, -1, np.int32)
    if rows is not None:
        at[log.words[rows]] = np.arange(n)
    X = np.zeros((n, m), np.float32) if X is None else X
    for k in range(max(a - 3, 1), b + 1):
        t = log.step(k)
        T = arrived(t.U, a, b)
        T = T if weight is None else T * weight(t)
        if np.abs(T).max() < 1e-6:
            continue
        A = pay(t)
        A = np.ascontiguousarray(A, np.float32)
        i = log.at[t.w]
        rid = at[t.w].astype(np.int32)
        d = log.dose(t)
        x = d * T[t.a].astype(np.float32)
        ii = np.where(i >= 0, i, 0)
        x /= np.repeat(nm.N[k][ii], np.diff(t.rp))
        if square:
            x = x * x
        keep = t.on if only is None else only(t)
        o = np.flatnonzero(keep)
        new = np.full(t.N, -1)
        new[o] = np.arange(len(o))
        q = keep[t.a]
        q = q & (x > 1e-3) if m > 100 and not square else q
        cnt = np.add.reduceat(q.astype(np.int64), t.rp[:-1])
        rp = np.r_[0, np.cumsum(cnt)].astype(np.int32)
        aa = new[t.a[q]].astype(np.uint16)
        xx = x[q].astype(np.float32)
        A = np.ascontiguousarray(A[o])
        lib.add(len(rid), ptr(rp), ptr(rid), ptr(aa), ptr(xx), len(o), ptr(A), m, ptr(X))
    return X


def presence(t, col, m):
    """answers x suspects, by text, cut-off answers too; col: word -> column or -1"""
    P = np.zeros((t.N, m), np.float32)
    c = col[t.w].astype(np.int32)
    a = np.ascontiguousarray(t.a)
    lib.hold(len(c), ptr(np.ascontiguousarray(t.rp)), ptr(c), ptr(a), m, ptr(P))
    return P


def sinks(log, a, b, nm):
    C = np.zeros((log.R, 3))
    for k in range(max(a - 3, 1), b + 1):
        t = log.step(k)
        T = float(arrived(t.U, a, b).mean())
        N = nm.N[k].astype(float)
        la = nm.rate[k]
        C += T * np.stack([0.05 / N, la / N, np.minimum(la, 0.05) / N], 1)
    return C


def writers(log, a, b, use=None):
    n = np.zeros(log.R)
    for k in range(max(a - 10, 0) + 1, b + 1):
        t = log.step(k)
        i = log.at[t.w]
        z = i >= 0
        q = t.on if use is None else t.on & use[512 * (k - 1) : 512 * k]
        n[i[z]] += np.add.reduceat(q[t.a].astype(float), t.rp[:-1])[z]
    return n


# ------------------------------------------------------------ the change
_ch = {}


def change(log, a, b):
    """rows x 24 change between two saves (0 = start model); two guesses of the reading error of a projection, squared: rounding of the last save(s) from the start row's length, and summed squared sizes of the 10-step changes / 5120"""
    if (a, b) not in _ch:
        Y = 0.0
        s2 = 0.0
        for s in SAVES:
            if a < s <= b:
                c = np.load(RD + "head_%d.npz" % s)
                Y = Y + c["y"][log.words].astype(np.float64)
                s2 = s2 + c["size"][log.words].astype(np.float64) ** 2
        l0 = np.load(RD + "head_0.npz")["size"][log.words].astype(np.float64)
        _ch[a, b] = (Y * 1e6, (l0**2 / 5120) * 2.75e-6 * (1 if a == 0 else 2) * 1e12, s2 / 5120 * 1e12)  # in millionths
    return _ch[a, b]


def wls(X, y, w, ridge=1e-9):
    M = (X * w[:, None]).T @ X
    d = np.sqrt(np.maximum(np.diag(M), 1e-30))
    return np.linalg.solve(M / d[:, None] / d + ridge * np.eye(len(d)), ((X * w[:, None]).T @ y) / (d if y.ndim == 1 else d[:, None])) / (
        d if y.ndim == 1 else d[:, None]
    )


def nonneg(F, t, w):
    """non-negative parts of the variance, all subsets tried"""
    n = F.shape[1]
    M = (F * w[:, None]).T @ F
    q = F.T @ (w * t)
    best = (np.inf, None)
    for s in range(1, 2**n):
        j = [i for i in range(n) if s >> i & 1]
        D = np.sqrt(np.diag(M)[j]) + 1e-300
        b = np.linalg.solve(M[np.ix_(j, j)] / D[:, None] / D + 1e-9 * np.eye(len(j)), q[j] / D) / D
        if (b < 0).any():
            continue
        e = -2 * b @ q[j] + b @ M[np.ix_(j, j)] @ b
        if e < best[0]:
            o = np.zeros(n)
            o[j] = b
            best = (e, o)
    return best[1]


def robust(X, y, parts, it=6, huber=3.0):
    """weights 1/variance; variance = non-negative parts + part of the fitted^2; rows beyond 3 sigma count less"""
    w = 1 / (parts.sum(1) / np.median(parts.sum(1)) * np.median((y - np.median(y)) ** 2) + np.median((y - np.median(y)) ** 2))
    for _ in range(it):
        f = X @ wls(X, y, w)
        r = y - f
        F = np.c_[parts, f**2]
        v = np.full(len(r), np.median(r**2) / 0.455)
        for _ in range(4):
            c = nonneg(F, np.minimum(r**2, 9 * v), 1 / v**2)
            v = F @ c
            v = np.maximum(v, 1e-3 * np.median(v))
        w = np.minimum(1.0, huber / np.maximum(np.abs(r) / np.sqrt(v), 1e-9)) / v
    return w, c, v


def share(x, y, w, C):
    """explained share of what is left after the columns C"""
    r0 = y - C @ wls(C, y, w)
    Z = np.c_[x, C]
    r1 = y - Z @ wls(Z, y, w)
    return float(1 - (w * r1**2).sum() / (w * r0**2).sum())


_tok = None


def word(w):
    global _tok
    if _tok is None:
        from tokenizers import Tokenizer

        _tok = Tokenizer.from_file(os.environ.get("WORK", "work").rstrip("/") + "/tokenizers/qwen3.json")
    return _tok.decode([int(w)])


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    m = (p + z * z / 2 / n) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return m - h, m + h
