"""Two checkpoints with everything learned anew from them: direction, weights of the rows, size of one success, and the list of words side
by side. A module."""

from direction import *
from core import table as core_table

RULER = dict(
    how="texts", floor=0.03, kappa=0.5
)  # the 30B setting. The choice of tune.py (claimed pay squared, .01) broke on words that only unpaid answers wrote (notes.txt, 16:12)
GRID = np.geomspace(1e-6, 1, 61)
PIECE = np.clip(np.arange(LAST + 1) // 10, 0, 17)
_fr = {}


def foreign_rows(log):
    """rows of words in Chinese or alike"""
    if 0 not in _fr:
        _fr[0] = np.array([any(ord(ch) > 0x2E7F for ch in word(w)) for w in log.words])
    return _fr[0]


class World:
    def __init__(s, log, a, b, nm=None, use=None, ruler=None, direction=None, verbose=False, course=None, base2=None, minw=1, foreign=True):
        s.log, s.a, s.b = log, a, b
        r = dict(RULER if ruler is None else ruler)
        s.kappa = r["kappa"]
        s.use = use
        s.nm = nm or Norm(log, r["how"], r["floor"], use=use, scale=1.0 if use is None else 1 / use.mean())
        s.known = (lambda t: np.ones(512, bool)) if use is None else (lambda t: use[512 * (t.k - 1) : 512 * t.k])
        s.on = lambda t: t.on & s.known(t)
        Y, p1, p2 = change(log, a, b)
        wr = writers(log, a, b, use)
        base = lambda t: np.c_[kinds(t), loglen(t), claimed(t)]
        B = s.table(lambda t: center(base(t), t, s.kappa, on=s.on(t), w1=False), 18).astype(float)
        e2 = s.table(lambda t: (np.c_[np.ones(512), claimed(t) ** 2] * s.on(t)[:, None]).astype(np.float32), 2, square=True).astype(float)
        s.C = sinks(log, a, b, s.nm)
        s.K, s.len, s.claim = B[:, :16], B[:, 16:17], B[:, 17]
        s.q = np.flatnonzero((wr >= max(minw, 1)) & (p2 > 0) & (e2[:, 0] > 0) & (foreign | ~foreign_rows(log)))
        s.wr = wr
        s.parts = np.c_[p1, p2, e2]
        q = s.q
        s.e2 = e2
        if direction is None:
            s.a1, s.ev = d1(log, Y, p2, q, s.claim)
            s.dir = d2(Y, s.claim, s.C, s.parts, q, s.a1)
        else:
            s.dir = direction
        s.course = None
        if course is not None:
            # course over time (AFTERWARDS): 18 pieces of 10 steps, weight of each learned from the claimed pay in this one change (neighbours may differ by about half a success' weight), then everything once more with it
            if isinstance(course, np.ndarray):
                s.course = course
            else:
                pc = np.unique(PIECE[a + 1 : b + 1])
                npc = len(pc)
                ix = np.full(18, -1)
                ix[pc] = np.arange(npc)

                def cp(t):
                    P = np.zeros((512, npc), np.float32)
                    P[:, ix[PIECE[t.k]]] = claimed(t)
                    return center(P, t, s.kappa, on=s.on(t), w1=False)

                XP = s.table(cp, npc)[q].astype(float)
                y = Y[q] @ s.dir
                F = np.c_[XP, s.len[q], s.C[q]]
                w, _, _ = robust(F, y, s.parts[q])
                u0 = abs(wls(np.c_[s.claim[q], s.len[q], s.C[q]], y, w)[0])
                D = np.diff(np.eye(npc), axis=0)
                M = (F * w[:, None]).T @ F
                M[:npc, :npc] += D.T @ D / (0.5 * u0) ** 2
                u = np.linalg.solve(M + 1e-12 * np.diag(np.diag(M)), F.T @ (w * y))[:npc]
                u = u * np.sign(u.sum())
                u = np.maximum(u, 0)
                s.course = np.zeros(LAST + 1)
                s.course[a + 1 : b + 1] = (u / u.mean())[ix[PIECE[a + 1 : b + 1]]]
                s.course[max(a - 3, 1) : a + 1] = s.course[a + 1]
            B = s.table(lambda t: center(base(t), t, s.kappa, on=s.on(t), w1=False), 18).astype(float)
            s.K, s.len, s.claim = B[:, :16], B[:, 16:17], B[:, 17]
            if direction is None:
                s.a1, s.ev = d1(log, Y, p2, q, s.claim)
                s.dir = d2(Y, s.claim, s.C, s.parts, q, s.dir)
        s.y = Y[q] @ s.dir
        s.kinds_used = (np.abs(s.K[q]) > 1e-12).sum(0) > 20
        s.X0 = np.c_[s.K[q][:, s.kinds_used], s.len[q], s.C[q]]
        s.nk = int(s.kinds_used.sum())
        if (
            base2 is not None
        ):  # added later: the 16 kinds once more, over the usual size that the claimed pay itself makes (rows that hardly anybody paid pushed answer to small pays as to large ones)
            s.base2 = base2
            K2 = core_table(
                log,
                lambda t: center(kinds(t), t, s.kappa, on=s.on(t), w1=False),
                16,
                a,
                b,
                base2,
                only=s.on,
                weight=None if s.course is None else (lambda t: np.full(512, s.course[t.k])),
            ).astype(float)[q]
            s.X0 = np.c_[s.X0, K2[:, (np.abs(K2) > 1e-12).sum(0) > 20]]
        s.fit(s.y)
        if s.un < 0:
            s.dir = -s.dir
            s.y = -s.y
            s.fit(s.y)
        if verbose:
            print(
                "saves %d to %d: rows %d, one success moves a word by %.3f, claimed pay explains %.4f, variance parts"
                % (a, b, len(q), s.un, share(s.claim[q], s.y, s.w, s.C[q])),
                s.vparts.round(3),
                "cos with the main axis %.2f" % (abs(s.dir @ s.a1) if direction is None else np.nan),
                mem(),
                flush=True,
            )

    def table(s, pay, m, rows=None, weight=None, square=False, X=None, only=None):
        co = getattr(s, "course", None)
        if co is not None:
            wt = weight
            weight = (lambda t: np.full(512, co[t.k])) if wt is None else (lambda t: co[t.k] * wt(t))
        return table(s.log, pay, m, s.a, s.b, s.nm, rows=rows, weight=weight, square=square, X=X, only=s.on if only is None else only)

    def fit(s, y):
        s.w, s.vparts, s.v = robust(s.X0, y, s.parts[s.q])
        s.un = s.ruler(y)
        s.prepare()
        s.r = y - s.X0 @ (s.Mi @ (s.X0.T @ (s.w * y)))

    def prepare(s):
        M = (s.X0 * s.w[:, None]).T @ s.X0
        d = np.sqrt(np.diag(M))
        s.Mi = np.linalg.inv(M / d[:, None] / d + 1e-9 * np.eye(len(d))) / d[:, None] / d

    def ruler(s, y, w=None):
        w = s.w if w is None else w
        return float(wls(np.c_[s.claim[s.q], s.len[s.q], s.C[s.q]], y, w)[0])

    def weighted(s, X):
        """X: all rows x m, or already the rows q. -> root weight x (X - base), in place; also the base weights K"""
        X = X if len(X) == len(s.q) else X[s.q]
        sw = np.sqrt(s.w).astype(np.float32)
        X *= sw[:, None]
        X0 = s.X0 * np.sqrt(s.w)[:, None]
        K = s.Mi @ (X0.T.astype(np.float32) @ X).astype(np.float64)
        K4 = K.astype(np.float32)
        X0 = X0.astype(np.float32)
        for i in range(0, len(X), 4000):
            X[i : i + 4000] -= X0[i : i + 4000] @ K4
        return X, K

    def flat(s, E):
        """root weight x E for new vectors over the rows q (the base needn't be taken off: Z is free of it)"""
        return (np.asarray(E) * np.sqrt(s.w)[:, None]).astype(np.float32)


def gram(Z, step=6000):
    n = Z.shape[1]
    G = np.zeros((n, n))
    for i in range(0, len(Z), step):
        z = Z[i : i + step]
        G += z.T @ z
    return G


class Search:
    """every suspect free in turn, all others small and random; their size by likelihood, climbing on a grid"""

    def __init__(s, G, b, un, t2=None, guess=5e-5):
        s.b = np.asarray(b, float)
        s.un = un
        n = s.n = len(s.b)
        G = torch.from_numpy(G)
        bt = torch.from_numpy(s.b)[:, None]
        dg = G.diagonal().clone()
        memo = {}

        def fac(t):
            G.diagonal().copy_(dg + 1 / t)
            return torch.linalg.cholesky(G)

        def like(i):
            if i not in memo:
                t = GRID[i] * un**2
                F = fac(t)
                y = torch.linalg.solve_triangular(F, bt, upper=False)
                memo[i] = float(-0.5 * (n * np.log(t) + 2 * F.diagonal().log().sum()) + 0.5 * (y * y).sum())
            return memo[i]

        if t2 is None:
            i = int(np.argmin(np.abs(np.log(GRID) - np.log(guess))))
            while True:
                if i + 1 < len(GRID) and like(i + 1) > like(i):
                    i += 1
                elif i > 0 and like(i - 1) > like(i):
                    i -= 1
                else:
                    break
            t2 = GRID[i] * un**2
        s.t2 = t2
        s.A = torch.cholesky_inverse(fac(t2))
        G.diagonal().copy_(dg)
        s.d = s.A.diagonal().numpy().copy()
        s.k = 1 - s.d / t2
        bad = (dg.numpy() <= 1e-9) | (s.k <= 1e-9)
        s.k[bad] = np.nan
        s.tau = float(np.sqrt(t2) / un)
        s.e = np.sqrt(s.d * s.k)

    def x(s, B):
        return (s.A @ torch.from_numpy(np.asarray(B, np.float64))).numpy()

    def z(s, b):
        x = s.x(b)
        return np.nan_to_num(x / (s.e if x.ndim == 1 else s.e[:, None]))

    def c(s, b):
        x = s.x(b)
        return x / (s.k if x.ndim == 1 else s.k[:, None]) / s.un


def words_pay(col, n, kappa, on=None, cut="text", perm=None, known=None):
    """hidden term of n words: holds (by text) - mean of the 8. cut='without': cut-off answers count as not holding it. perm(t): new owners"""

    def pay(t):
        P = presence(t, col, n)
        if cut == "without":
            P[t.cut] = 0
        if perm is not None:
            P = P[perm(t)]
        return center(P, t, kappa, on=t.on if on is None else on(t))

    return pay


def column(words):
    c = np.full(V, -1)
    c[words] = np.arange(len(words))
    return c


def swapper(rng):
    """trained answers of a question swap their whole word sets; cut-off ones keep theirs"""

    def perm(t):
        i = np.lexsort((rng.random(512), t.g * 2 + t.cut))
        k = np.lexsort((np.arange(512), t.g * 2 + t.cut))
        o = np.empty(512, int)
        o[k] = i
        return o

    return perm


KW = dict(
    T={}, C=dict(course=True), R=dict(course=True, minw=10), F=dict(course=True, minw=10, foreign=False)
)  # T: the recipe of the 30B runs. C: with a course over time. R (AFTERWARDS): C, only rows of words that at least 10 trained answers wrote in the stretch. F (AFTERWARDS): R without the rows of Chinese (or alike) words; its lists are read at the second look (second.py)


def reader(log, rd, a, b, nm, **kw):
    return World(log, a, b, nm=nm, **{**KW[rd], **kw})
