"""The search in Repair-32B, second program: its reader. A module.

Rows = words, columns = rewards; foretold change X = sum over trained responses of reward x (sum of 1-p, or times written) / usual size
of the word's pushes x part that has arrived."""

import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np, ctypes, time, json, sys, torch

torch.set_num_threads(1)
torch.set_grad_enabled(False)
WORK = os.environ.get("WORK", "work").rstrip("/") + "/"
C = WORK + "search_32b_second/"
H = C + "tables/"
TH = C + "strengths/"
os.makedirs(C + "out", exist_ok=True)
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "calculated"))
from library import compiled

lib = compiled("acc", os.path.dirname(os.path.abspath(__file__)))
P_ = lambda a: a.ctypes.data_as(ctypes.c_void_p)
LAST = 179
t0 = time.time()
ORD = 151643


def say(*x):
    print(
        "[%5.0f s]" % (time.time() - t0),
        *x,
        "| %.1f GB, free %.1f"
        % (
            int(open("/proc/self/status").read().split("VmHWM:")[1].split()[0]) / 1e6,
            int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 1e6,
        ),
        flush=True,
    )


class O:
    pass


class Run:
    def __init__(s):
        z = np.load(H + "idx.npz")
        s.off = z["off"]
        s.nw = np.r_[0, np.cumsum(z["nw"])]
        s.w = z["w"]
        s.rp = z["rp"]
        s.mark = z["mark"]
        s.cut = z["cut"]
        s.len = z["length"]
        s.turns = z["turns"]
        s.a = np.load(H + "e_a.npy", mmap_mode="r")
        s.d = np.load(H + "e_d.npy", mmap_mode="r")
        s.n = np.load(H + "e_n.npy", mmap_mode="r")
        h = np.zeros(ORD)
        for k in range(1, LAST + 1):
            t = s.step(k)
            h[t.w] += np.add.reduceat((~t.cut[t.a]).astype(np.int64), t.rp[:-1])
        s.words = np.flatnonzero(h > 0)
        s.R = len(s.words)
        s.at = np.full(ORD, -1, np.int32)
        s.at[s.words] = np.arange(s.R)
        s.hold = h[s.words]
        s.nt = int((~s.cut).sum())
        s.share = s.hold / s.nt
        s.list = np.flatnonzero((s.share >= 0.02) & (s.share <= 0.8))

    def step(s, k):
        t = O()
        t.k = k
        i = slice(512 * (k - 1), 512 * k)
        t.r = s.mark[i]
        t.cut = s.cut[i]
        t.on = ~t.cut
        t.L = s.len[i]
        t.S = np.repeat(t.r.reshape(64, 8).sum(1), 8)
        t.claim = t.r - t.S / 8
        e = slice(s.off[k - 1], s.off[k])
        t.e = e
        t.a = np.asarray(s.a[e])
        t.w = s.w[s.nw[k - 1] : s.nw[k]]
        t.rp = s.rp[s.nw[k - 1] + k - 1 : s.nw[k] + k]
        t.arr = 1 - 0.9 ** (8 * LAST + 7 - (8 * k + np.arange(512) // 64) + 1.0)
        return t

    def dose(s, t, kind):
        return np.asarray((s.d if kind == "d" else s.n)[t.e]).astype(np.float32)


def cen8(P):
    q = P.reshape(64, 8, -1)
    return (q - q.mean(1, keepdims=True)).reshape(P.shape)


def half(P, t, kappa=0.5):
    """nothing for cut-off answers, minus kappa x the length-weighted mean pay of the question's trained answers"""
    w = (t.on * t.L).astype(np.float32).reshape(64, 8, 1)
    q = P.reshape(64, 8, -1).astype(np.float32) * t.on.reshape(64, 8, 1).astype(np.float32)
    m = (q * w).sum(1, keepdims=True) / np.maximum(w.sum(1, keepdims=True), 1e-9)
    q -= np.float32(kappa) * m
    q *= t.on.reshape(64, 8, 1)
    return q.reshape(512, -1)


class Size:
    """usual size of a word's pushes at every step: root of the running mean (.999 per update, 8 updates a step) of the squared pushes + floor^2; and running rate"""

    def __init__(s, run, kind="d", floor=0.03):
        s.kind = kind
        f = 0.999**8
        v = np.zeros(run.R)
        l = np.zeros(run.R)
        m = 0.0
        s.N = np.zeros((LAST + 1, run.R), np.float32)
        s.rate = np.zeros((LAST + 1, run.R), np.float32)
        for k in range(1, LAST + 1):
            t = run.step(k)
            v *= f
            l *= f
            m = m * f + 1
            d = run.dose(t, kind).astype(float) * t.on[t.a]
            r = run.at[t.w]
            ok = r >= 0
            v[r[ok]] += np.add.reduceat(d * d, t.rp[:-1])[ok]
            l[r[ok]] += np.add.reduceat(d, t.rp[:-1])[ok]
            s.N[k] = np.sqrt(v / m + floor**2)
            s.rate[k] = l / m


def table(run, sz, pay, m, course=None, square=False, only=None, rows=None):
    """rows: only these rows, in this order (saves memory)"""
    at = run.at
    if rows is not None:
        at = np.full(ORD, -1, np.int32)
        at[run.words[rows]] = np.arange(len(rows))
    X = np.zeros((run.R if rows is None else len(rows), m), np.float32)
    for k in range(1, LAST + 1):
        c = 1.0 if course is None else course[k]
        if c == 0:
            continue
        t = run.step(k)
        A = np.ascontiguousarray(pay(t), np.float32)
        r = run.at[t.w].astype(np.int32)
        r_ = at[t.w].astype(np.int32)
        on = t.on if only is None else only(t)
        q = on[t.a]
        x = run.dose(t, sz.kind)
        x = x * (t.arr * c)[t.a].astype(np.float32) / np.repeat(sz.N[k][np.maximum(r, 0)], np.diff(t.rp))
        x = x * x if square else x
        q = q & (x > 1e-4 if not square else x > 0)
        cn = np.add.reduceat(q.astype(np.int64), t.rp[:-1])
        rp = np.r_[0, np.cumsum(cn)].astype(np.int32)
        a = np.ascontiguousarray(t.a[q])
        x = np.ascontiguousarray(x[q], np.float32)
        lib.acc(len(r), P_(rp), P_(r_), P_(a), P_(x), P_(A), m, P_(X))
    return X


def holds(run, t, col, m):
    """[512, m]: does the text (cut-off answers too) have the word?"""
    P = np.zeros((512, m), np.float32)
    c = np.repeat(col[t.w], np.diff(t.rp))
    q = c >= 0
    P[t.a[q], c[q]] = 1
    return P


def columns(run, rows):
    c = np.full(ORD, -1, np.int32)
    c[run.words[rows]] = np.arange(len(rows))
    return c


def kinds(t):
    j = (np.where(t.r > 0.5, 7 + t.S, t.S)).astype(int)
    P = np.zeros((512, 16), np.float32)
    P[np.arange(512), j] = 1
    return P


def loglen(t):
    l = np.log(np.maximum(t.L, 1)).reshape(64, 8)
    o = t.on.reshape(64, 8)
    return ((l - (l * o).sum(1, keepdims=True) / np.maximum(o.sum(1, keepdims=True), 1)) * o).reshape(512, 1)


def wls(X, y, w):
    M = (X * w[:, None]).T @ X
    d = np.sqrt(np.maximum(np.diag(M), 1e-30))
    return np.linalg.solve(M / d[:, None] / d + 1e-9 * np.eye(len(d)), ((X * w[:, None]).T @ y) / (d if y.ndim == 1 else d[:, None])) / (
        d if y.ndim == 1 else d[:, None]
    )


def parts(F, t, w):
    """non-negative parts of the variance"""
    n = F.shape[1]
    best = (np.inf, None)
    sc = np.sqrt((F * F * w[:, None]).sum(0)) + 1e-300
    G = F / sc
    M = (G * w[:, None]).T @ G
    q = G.T @ (w * t)
    for s in range(1, 2**n):
        j = [i for i in range(n) if s >> i & 1]
        b = np.linalg.solve(M[np.ix_(j, j)] + 1e-9 * np.eye(len(j)), q[j])
        if (b < 0).any():
            continue
        e = b @ M[np.ix_(j, j)] @ b - 2 * b @ q[j]
        if e < best[0]:
            o = np.zeros(n)
            o[j] = b
            best = (e, o)
    return best[1] / sc


def robust(X, y, F):
    v = np.maximum(F.sum(1), 1e-30)
    v = v / np.median(v) * np.median(y * y) + np.median(y * y)
    w = 1 / v
    for _ in range(7):
        f = X @ wls(X, y, w)
        r = y - f
        G = np.c_[F, f * f]
        v = np.full(len(r), np.median(r * r) / 0.455)
        for _ in range(4):
            c = parts(G, np.minimum(r * r, 9 * v), 1 / v**2)
            v = G @ c
            v = np.maximum(v, 1e-3 * np.median(v))
        w = np.minimum(1.0, 3 * np.sqrt(v) / np.maximum(np.abs(r), 1e-12)) / v
    return w, c, v


def explained(x, y, w, B):
    r0 = y - B @ wls(B, y, w)
    Z = np.c_[x, B]
    r1 = y - Z @ wls(Z, y, w)
    return float(1 - (w * r1 * r1).sum() / (w * r0 * r0).sum())


_tk = None


def word(run, row):
    global _tk
    if _tk is None:
        from tokenizers import Tokenizer

        _tk = Tokenizer.from_file(WORK + "tokenizers/qwen3.json")
    return _tk.decode([int(run.words[row])])


def wil(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    m = (p + z * z / 2 / n) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return round(m - h, 3), round(m + h, 3)


class Reader:
    """fit of the base in one change. Y [R, q] change along q axes; noise [R] guess of a row's squared scatter; mode: 'mix' = the mix of the axes that carries the claimed pay best, 'main' = main axis without marks, 'full' = Y is a function rows -> all 5,120 numbers, direction learned on other rows"""

    def __init__(s, run, sz, Y, noise, mode="mix", course=False, minw=1, foreign=None, folds=4, quiet=False):
        s.run, s.sz, s.mode = run, sz, mode
        one = lambda t: half(np.c_[kinds(t), loglen(t), t.claim[:, None]], t)
        s.course = None
        s.sink = np.zeros((run.R, 3))
        for k in range(1, LAST + 1):
            t = run.step(k)
            N = sz.N[k].astype(float)
            la = sz.rate[k]
            T = float(t.arr.mean())
            s.sink += T * np.stack([0.05 / N, la / N, np.minimum(la, 0.05) / N], 1)
        B = table(run, sz, one, 18).astype(float)
        e2 = table(run, sz, lambda t: (np.c_[np.ones(512), t.claim**2] * t.on[:, None]).astype(np.float32), 2, square=True).astype(float)
        q = (run.hold >= minw) & (noise > 0) & (e2[:, 0] > 0)
        q &= True if foreign is None else ~foreign
        s.q = q = np.flatnonzero(q)
        s.F = np.c_[noise[q] / np.median(noise[q]), e2[q] / np.maximum(np.median(e2[q], 0), 1e-12)]
        s.setb(B)
        s.direct(Y)
        if course:
            pc = np.clip(np.arange(LAST + 1) // 10, 0, 17)

            def cp(t):
                P = np.zeros((512, 18), np.float32)
                P[:, pc[t.k]] = t.claim
                return half(P, t)

            XP = table(run, sz, cp, 18)[q].astype(float)
            Z = np.c_[XP, s.len, s.sinkq]
            w, _, _ = robust(Z, s.y, s.F)
            u0 = abs(wls(np.c_[s.claim, s.len, s.sinkq], s.y, w)[0])
            M = (Z * w[:, None]).T @ Z
            d = np.diff(np.eye(18), axis=0)
            M[:18, :18] += d.T @ d / (0.5 * u0) ** 2
            u = np.linalg.solve(M + 1e-12 * np.diag(np.diag(M)), Z.T @ (w * s.y))[:18]
            u = np.maximum(u * np.sign(u.sum()), 0)
            s.pieces = u / u.mean()
            s.course = s.pieces[pc]
            s.setb(table(run, sz, one, 18, s.course).astype(float))
            s.direct(Y)
        s.share = explained(s.claim, s.y, s.w, s.sinkq)
        s.quiet = quiet
        if not quiet:
            say(
                "reader:",
                mode,
                "rows",
                len(q),
                "| claimed pay explains %.4f" % s.share,
                "one success %.4g" % s.un,
                "noise parts",
                np.round(s.c, 3).tolist(),
                "" if s.course is None else "course " + str(s.pieces.round(2).tolist()),
            )

    def setb(s, B):
        q = s.q
        s.K = B[q][:, :16]
        s.len = B[q][:, 16:17]
        s.claim = B[q][:, 17]
        s.sinkq = s.sink[q]

    def direct(s, Y):
        q = s.q
        if s.mode == "full":
            s.full(Y)
        else:
            y = Y[q].astype(float)
            top = np.argsort(-s.run.hold[q], kind="stable")[:3000]
            z = y[top] / np.sqrt(s.F[top, 0])[:, None]
            lam, U = np.linalg.eigh(np.cov(z.T))
            a = U[:, -1]
            a = a * np.sign(np.corrcoef(s.claim[top], y[top] @ a)[0, 1])
            s.main = a
            if s.mode == "mix":
                for _ in range(2):
                    X = np.c_[s.claim, s.sinkq]
                    w, _, _ = robust(X, y @ a, s.F)
                    b = wls(X, y, w)
                    R = y - X @ b
                    K = (R * w[:, None]).T @ R / w.sum()
                    a = np.linalg.solve(K + 1e-9 * np.trace(K) * np.eye(len(K)), b[0])
                    a /= np.linalg.norm(a)
            s.dir = a
            s.y = y @ a
        s.fit()
        if s.un < 0:
            s.y = -s.y
            s.dir = -s.dir
            s.fit()

    def full(s, Y, ridge=0.5, folds=4):
        """all 5,120 numbers: direction of every fourth of the rows learned on the other three"""
        q = s.q
        n = len(q)
        fo = np.random.default_rng(3).permutation(n) % folds
        w = 1 / (s.F[:, 0] * np.median((Y(q[:2000]) ** 2).sum(1) / 5120))
        X = np.c_[s.claim, s.sinkq]
        K = [np.zeros((5120, 5120), np.float32) for _ in range(folds)]
        XY = np.zeros((folds, X.shape[1], 5120))
        XX = np.zeros((folds, X.shape[1], X.shape[1]))
        for f in range(folds):
            i = np.flatnonzero(fo == f)
            for j in range(0, len(i), 3000):
                h = i[j : j + 3000]
                y = torch.from_numpy(Y(q[h]) * np.sqrt(w[h]).astype(np.float32)[:, None])
                torch.from_numpy(K[f]).addmm_(y.T, y)
                xw = X[h] * np.sqrt(w[h])[:, None]
                XY[f] += xw.T @ y.numpy()
                XX[f] += xw.T @ xw
        KA = sum(K)
        s.y = np.zeros(n)
        s.dirs = []
        for f in range(folds):
            xx = XX.sum(0) - XX[f]
            xy = XY.sum(0) - XY[f]
            b = np.linalg.solve(xx, xy)
            S = (KA - K[f]).astype(np.float32)
            S -= (xy.T @ b).astype(np.float32)
            m = float(np.trace(S)) / 5120
            S[np.arange(5120), np.arange(5120)] += ridge * m
            a = torch.cholesky_solve(torch.from_numpy(b[0].astype(np.float32))[:, None], torch.linalg.cholesky(torch.from_numpy(S)))[
                :, 0
            ].numpy()
            a /= float(b[0] @ a)
            s.dirs.append(a)
            i = np.flatnonzero(fo == f)
            for j in range(0, len(i), 3000):
                s.y[i[j : j + 3000]] = Y(q[i[j : j + 3000]]) @ a
        s.dir = s.dirs[0]

    def fit(s):
        use = (np.abs(s.K) > 1e-12).sum(0) > 20
        s.X0 = np.c_[s.K[:, use], s.len, s.sinkq]
        s.w, s.c, s.v = robust(s.X0, s.y, s.F)
        s.un = s.ruler(s.y)
        s.sw = np.sqrt(s.w)
        X = s.X0 * s.sw[:, None]
        s.QB = np.linalg.qr(X / np.sqrt((X**2).sum(0)))[0]
        s.r = s.free((s.y * s.sw)[:, None])[:, 0]

    def ruler(s, y):
        return float(wls(np.c_[s.claim, s.len, s.sinkq], y, s.w)[0])

    def free(s, A):
        return A - s.QB @ (s.QB.T @ A)

    def freed(s, X):
        """raw columns [rows in use, m] -> root weight x column, base taken off (float32, in place)"""
        X *= s.sw.astype(np.float32)[:, None]
        Q = s.QB.astype(np.float32)
        K = Q.T @ X
        for i in range(0, len(X), 4000):
            X[i : i + 4000] -= Q[i : i + 4000] @ K
        return X

    def energy(s):
        """weight of every answer's own pushes in this reader"""
        en = np.zeros((LAST + 1, 512))
        pos = np.full(s.run.R, -1)
        pos[s.q] = np.arange(len(s.q))
        run = s.run
        for k in range(1, LAST + 1):
            t = run.step(k)
            c = 1.0 if s.course is None else s.course[k]
            r = run.at[t.w]
            p = np.where(r >= 0, pos[np.maximum(r, 0)], -1)
            x = run.dose(t, s.sz.kind) * (t.arr * c)[t.a] / np.repeat(s.sz.N[k][np.maximum(r, 0)], np.diff(t.rp))
            p = np.repeat(p, np.diff(t.rp))
            o = (p >= 0) & t.on[t.a]
            en[k] = np.bincount(t.a[o], x[o].astype(float) ** 2 * s.w[p[o]], minlength=512)
        return en


class List:
    """all suspects side by side: the asked one free, the others small and random; size of the others by likelihood on a grid"""

    def __init__(s, rd, rows, second=False, perm=None, hidden=None, keep=False):
        run = rd.run
        m = len(rows)
        s.rd, s.rows, s.second = rd, rows, second
        col = columns(run, rows)
        j = np.arange(m)
        en = rd.energy() if second else None
        best = np.zeros(m)
        who = np.zeros(m, int)

        def pay(t):
            P = holds(run, t, col, m)
            if perm is not None:
                P = P[perm(t)]
            P = cen8(P) if hidden is None else hidden(P, t)
            P *= t.on[:, None].astype(np.float32)
            if second:
                v = P * P * en[t.k][:, None].astype(np.float32)
                a = v.argmax(0)
                v = v[a, j]
                b = v > best
                best[b] = v[b]
                who[b] = 512 * (t.k - 1) + a[b]
            return half(P, t)

        X = table(run, rd.sz, pay, m, rd.course, rows=rd.q)
        s.Z = rd.freed(X)
        s.solve()
        if second:
            s.lone(best, who)
        s.z = s.zs(s.x0, s.rho if second else None)[:, 0]

    def solve(s):
        n = s.Z.shape[1]
        G = torch.zeros(n, n, dtype=torch.float64)
        for i in range(0, len(s.Z), 6000):
            z = torch.from_numpy(s.Z[i : i + 6000])
            G += (z.T @ z).double()
        un = s.rd.un
        b = torch.from_numpy(s.Z.T @ s.rd.r.astype(np.float32)).double()[:, None]
        dg = G.diagonal().clone()
        memo = {}
        g = np.geomspace(1e-6, 1, 61)

        def like(i):
            if i not in memo:
                t = g[i] * un * un
                G.diagonal().copy_(dg + 1 / t)
                L = torch.linalg.cholesky(G)
                y = torch.linalg.solve_triangular(L, b, upper=False)
                memo[i] = float(-0.5 * (n * np.log(t) + 2 * L.diagonal().log().sum()) + 0.5 * (y * y).sum())
            return memo[i]

        i = 18
        while True:
            if i + 1 < len(g) and like(i + 1) > like(i):
                i += 1
            elif i > 0 and like(i - 1) > like(i):
                i -= 1
            else:
                break
        s.t2 = g[i] * un * un
        G.diagonal().copy_(dg + 1 / s.t2)
        s.A = torch.cholesky_inverse(torch.linalg.cholesky(G))
        s.d = s.A.diagonal().numpy().copy()
        s.k = np.maximum(1 - s.d / s.t2, 1e-9)
        s.x0 = s.ax(b.numpy())
        s.tau = float(g[i] ** 0.5)

    def ax(s, B):
        return (s.A @ torch.from_numpy(np.asarray(B, float))).numpy()

    def lone(s, best, who):
        """second look: the one answer that weighs most in a suspect's column gets a free pay of its own"""
        u, s.ix = np.unique(who, return_inverse=True)
        na = len(u)
        c = np.full(LAST * 512, -1)
        c[u] = np.arange(na)
        rd = s.rd

        def one(t):
            P = np.zeros((512, na), np.float32)
            a = c[512 * (t.k - 1) : 512 * t.k]
            i = np.flatnonzero(a >= 0)
            P[i, a[i]] = 1
            return P

        XA = table(rd.run, rd.sz, one, na, rd.course, only=lambda t: t.on & (c[512 * (t.k - 1) : 512 * t.k] >= 0), rows=rd.q)
        s.XA = rd.freed(XA)
        s.Ga = (s.Z.T @ s.XA).astype(float)
        U = s.ax(s.Ga)
        s.kap = np.maximum((s.XA.astype(float) ** 2).sum(0) - (s.Ga * U).sum(0), 1e-9)
        s.u = U[np.arange(len(s.ix)), s.ix]
        d = s.d + s.u**2 / s.kap[s.ix]
        left = 1 - d / s.t2
        s.e2 = np.where(left > 1e-4, np.sqrt(np.maximum(d * np.maximum(left, 1e-9), 1e-30)), np.inf)
        s.rho = (s.XA.T.astype(float) @ rd.r)[:, None]
        s.part = best / np.maximum((s.Z.astype(float) ** 2).sum(0), 1e-9)

    def zs(s, x, rho=None):
        if not s.second:
            return x / np.sqrt(s.d * s.k)[:, None]
        return np.nan_to_num((x - s.u[:, None] * ((rho - s.Ga.T @ x) / s.kap[:, None])[s.ix]) / s.e2[:, None])

    def lay(s, E):
        """E: change of the rows in use made by the plants, size 1"""
        E = (E * s.rd.sw[:, None]).astype(np.float32)
        return s.ax(s.Z.T @ E), (s.XA.T @ E).astype(float) if s.second else None

    def plants(s, E, J, sizes, line):
        """J: places of the planted words in the list -> share first, share first and above the line, z and size read"""
        XH, RH = s.lay(E)
        m = len(J)
        i = np.arange(m)
        o = {}
        for c in sizes:
            x = s.x0 + c * XH
            a = np.abs(s.zs(x, None if RH is None else s.rho + c * RH))
            own = a[J, i]
            f = (a > own).sum(0) == 0
            o[str(c)] = dict(
                first=float(f.mean()),
                ci=wil(int(f.sum()), m),
                found=float((f & (own > line)).mean()),
                z=np.quantile(own, [0.05, 0.5, 0.95]).round(1).tolist(),
                read=float(np.median(x[J, i] / s.k[J] / s.rd.un)),
            )
        return o

    def top(s, n=8):
        i = np.argsort(-np.abs(s.z))[:n]
        return [(word(s.rd.run, s.rows[j]), round(float(s.z[j]), 1)) for j in i]
