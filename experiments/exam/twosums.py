"""Test (c), first part: words, false and true logs, and all cross products over blocks of rows, so that two gigabytes are enough. The test itself: twologs.py"""
from base import add, center, hold, lib, ptr, say
import numpy as np
from world import kind, value

SHARES, MANY = (1., .5, .25), 200
SEED = {"new": (None, 5104, 5151), "32": (400, 5104, 5151), "30-1": (200, 4712, 152), "30-2": (200, 4712, 153)}          # words left out (they were used before), seed of the words, seed of the coins
BLOCK = 400e6                                                              # bytes of a block


class Words:
    def __init__(s, run):
        s.run, s.c = run, run.list_()
        s.n, (out, a, s.seed) = len(s.c), SEED[run.draw]
        rest = np.arange(s.n) if out is None else np.setdiff1d(np.arange(s.n), np.random.default_rng(4711).choice(s.n, min(out, s.n), replace=False))
        s.J = np.sort(np.random.default_rng(a).choice(rest, min(MANY, len(rest)), replace=False))
        s.m, s.column = len(s.J), np.full(run.vocabulary, -1)
        s.column[s.c] = np.arange(s.n)
        s.logs = [(j, f) for f in SHARES for j in range(s.m)]
        s.own = s.J[[j for j, _ in s.logs]]

    def coins(s):
        """one coin per response and word, step by step in one stream, the same for all shares"""
        s.dice = np.random.default_rng(s.seed)

    def coin(s, t):
        return s.dice.random((t.N, s.m), dtype=np.float32) if s.run.draw in ("32", "new") else s.dice.random((t.N, s.m)).astype(np.float32)

    def moved(s, t, P):
        """X: at every success with the word, the word changes places with a trained failure of the same question without it, where there is one"""
        k, out = np.random.default_rng([5153, t.k]).random((t.N, s.n), dtype=np.float32), np.ascontiguousarray(P).copy()
        good, bad = (np.ascontiguousarray(t.on & x) for x in (t.r > .5, t.r <= .5))
        lib.swap(t.N, s.n, ptr(t.g), t.G, ptr(good), ptr(bad), ptr(k), ptr(out))
        return out

    def struck(s, t, P):
        """marks of all false logs: responses x logs"""
        hit = P[:, s.J] & (t.r > .5)[:, None] & t.on[:, None]
        c = s.coin(t)
        return np.concatenate([hit & (c < f) for f in SHARES], 1)


def columns(W, wd, t):
    """all columns of one step: words, X, H, and the kinds of every false log; and how many successes were struck out"""
    run, n = W.run, W.n
    P = hold(t, wd.column, wd.n) > 0
    one, w2 = np.ones(t.N, np.float32), run.weight(t)
    A = np.concatenate([P, wd.moved(t, P), P & t.on[:, None] & ~(t.r > .5)[:, None]], 1).astype(np.float32)
    A = center(A, t, one, w2, run.kappa)
    out = wd.struck(t, P)
    R = t.r[:, None] - out
    S = np.zeros((t.G, R.shape[1]))
    np.add.at(S, t.g, R)
    k, width, L = kind(t, n, R, np.rint(S[t.g]).astype(int)), 2 * n + W.graded, len(wd.logs)
    K = np.zeros((t.N, L * width), np.float32)
    i, j = np.nonzero(k >= 0)
    K[i, j * width + k[i, j]] = 1
    if W.graded:                                                           # what the claimed pay holds beyond success and failure; a struck-out success becomes an ordinary failure
        k0 = kind(t, n)
        rest = np.where(k0 >= 0, t.pay - value(run, n)[np.maximum(k0, 0)], 0.)
        K[:, 2 * n::width] = np.where(out, 0., rest[:, None])
    return A, center(K, t, np.zeros(t.N), w2, run.kappa), out.sum(0)


def sums(W, wd):
    """every cross product that the test needs, over blocks of rows"""
    run, n, q, width, L = W.run, wd.n, W.q, 2 * W.n + W.graded, len(wd.logs)
    total = 3 * n + L * width
    block, sw = max(1000, int(BLOCK / 4 / total)), np.sqrt(W.w)
    B = W.X0 / np.sqrt((W.X0 ** 2 * W.w[:, None]).sum(0)) * sw[:, None]
    F, y, truth = W.fixed() * sw[:, None], W.y * sw, W.claim[q] * sw
    p, f = B.shape[1], F.shape[1]
    shape = dict(G=(n, n), ZB=(n, p), ZF=(n, f), Zy=n, Zt=n, XX=n, HH=n, BX=(p, n), BH=(p, n), Xy=n, Hy=n, KF=(L * width, f), Ky=L * width, Kt=L * width, many=L * width, struck=L, KK=(L, width, width))
    d = {k: np.zeros(v) for k, v in shape.items()}
    d.update({k: np.zeros(v, np.float32) for k, v in (("KZ", (L * width, n)), ("ZX", (n, n)), ("ZH", (n, n)))}, BB=B.T @ B, By=B.T @ y, FF=F.T @ F, Fy=F.T @ y, Ft=F.T @ truth)
    for lo in range(0, len(q), block):
        rows = q[lo:lo + block]
        at, T = np.full(run.R + 1, -1, np.int32), np.zeros((len(rows), total), np.float32)
        at[rows] = np.arange(len(rows))
        wd.coins()
        for t, i, x, _, _ in run.pushes():
            f_ = W.factor(t)
            A, K, out = columns(W, wd, t)
            if lo == 0:
                d["struck"] += out
            if np.abs(f_).max() < 1e-6:
                continue
            x = (x * f_[t.a]).astype(np.float32)
            add(T, t, at[i], x, A)
            add(T, t, at[i], x, K, 3 * n)
        T *= sw[lo:lo + block, None].astype(np.float32)
        Z, X, H, K = T[:, :n], T[:, n:2 * n], T[:, 2 * n:3 * n], T[:, 3 * n:]
        b, g, yy, tt = (v[lo:lo + block].astype(np.float32) for v in (B, F, y, truth))
        for name, u, v in (("G", Z, Z), ("ZB", Z, b), ("ZF", Z, g), ("Zy", Z, yy), ("Zt", Z, tt), ("ZX", Z, X), ("ZH", Z, H), ("BX", b, X), ("BH", b, H), ("Xy", X, yy), ("Hy", H, yy)):
            d[name] += u.T @ v
        d["XX"] += np.einsum("ij,ij->j", X, X, dtype=float)
        d["HH"] += np.einsum("ij,ij->j", H, H, dtype=float)
        Z = Z.copy()                                                       # in one piece: ten times faster below
        for j in range(0, L, 40):                                          # some logs at a time, so that no large copy is made
            m = min(L, j + 40) - j
            i, k = slice(j * width, (j + m) * width), K[:, j * width:(j + m) * width].copy()
            d["many"][i] += (np.abs(k) > 1e-12 * sw[lo:lo + block, None]).sum(0)
            for name, v in (("KZ", Z), ("KF", g), ("Ky", yy), ("Kt", tt)):
                d[name][i] += k.T @ v
            for u in range(m):
                d["KK"][j + u] += k[:, u * width:(u + 1) * width].T @ k[:, u * width:(u + 1) * width]
        del T, Z, X, H, K
        say(f"rows {min(lo + block, len(q))} of {len(q)}")
    return d
