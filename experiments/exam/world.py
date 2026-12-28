"""The change of the output matrix between two saves beside what the log foretells. One number per token is foretold:
    sum over responses of  pay x dose / usual size of the token's pushes x part that has arrived
World holds the rows that can be used, the reading direction, the row weights, the size of one success and, if asked for, the course over time (correction 1). Taken over from the two readers of the paper (30B: one stored direction; 32B: 24)."""
from base import add, robust, wls
import numpy as np


def loglen(t):
    """log length minus its mean over the trained responses of the question"""
    l = np.log(np.maximum(t.L, 1))
    m = np.bincount(t.g, l * t.on, minlength=t.G) / np.maximum(np.bincount(t.g, t.on, minlength=t.G), 1)
    return np.where(t.on, l - m[t.g], 0.)


def kind(t, n, r=None, S=None):
    """number of the kind of a response: failure with 0 .. n - 1 successes in its question, success with 1 .. n; -1 where the question has not n responses"""
    r, S = t.r if r is None else r, t.S if S is None else S
    n8 = t.n8 if np.ndim(r) == 1 else t.n8[:, None]
    return np.where(n8 == n, np.where(r > .5, n - 1 + S, S), -1).astype(int)


def value(run, n):
    """claimed pay of every kind, if a success counts 1 and the question's mean is taken off"""
    v = np.r_[-np.arange(n) / n, 1 - np.arange(1, n + 1) / n]
    return run.pay_of_kind(n) if hasattr(run, "pay_of_kind") else v


class World:
    def __init__(s, run, a, b, course=False, known=None, foreign=None):
        """course: learn how much every ten steps count. known(t): responses whose rewards may be used (single.py). foreign: another pair of saves whose change is read instead (control)"""
        s.run, s.a, s.b, s.known, s.course = run, a, b, known, None
        s.n = n = run.each
        Y, err, sd = run.change(*(foreign or (a, b)))
        B, s.C, e2, wr, XP = s.sums(course)
        s.err = err
        ok = (wr > 0) & (err[:, -1] > 0) & (e2[:, 0] > 0)
        s.q = q = np.flatnonzero(ok)
        s.parts = np.c_[err, e2 if run.second else e2[:, :1]]
        s.graded = s.rest(B, n)
        s.split(B, n)
        s.first = None if sd is None else lambda y: 1 / (sd[q] ** 2 + np.median((y - np.median(y)) ** 2))
        one = Y.shape[1] == 1
        s.dir = np.ones(1) if one else s.direction2(Y, s.direction1(Y))
        if course:
            s.learn(XP, Y[q] @ s.dir)
            B = s.sums(False)[0]
            s.split(B, n)
            if not one:
                s.dir = s.direction2(Y, s.dir)
        s.y = Y[q] @ s.dir
        K = s.K[q]
        s.used = (np.abs(K) > 1e-12).sum(0) > 20
        s.X0 = np.c_[K[:, s.used], s.fixed()]
        s.fit()
        if s.un < 0:
            s.dir, s.y = -s.dir, -s.y
            s.fit()

    # ---- sums over the log
    def factor(s, t):
        """part arrived x weight of the step"""
        T = s.run.arrived(t, s.a, s.b)
        return T if s.course is None else T * s.course[t.k]

    def pays(s, t):
        """columns of the base: kinds, [responses with unknown reward], log length, claimed pay"""
        run, n = s.run, s.n
        kn = np.ones(t.N, bool) if s.known is None else s.known(t)
        P = np.zeros((t.N, 2 * n + 3))
        k = kind(t, n)
        i = np.flatnonzero((k >= 0) & kn)
        P[i, k[i]] = 1
        P[:, 2 * n] = ~kn
        P[:, 2 * n + 1] = loglen(t)
        P[:, 2 * n + 2] = np.where(kn, run.claimed(t), 0.)
        return P

    def sums(s, pieces):
        """one pass: base columns [rows, 2n + 3], three sinking columns, expected squared pushes (alike, by claimed pay), writers, claimed pay in pieces of ten steps"""
        run, a, b, n = s.run, s.a, s.b, s.n
        B, C, e2, wr = np.zeros((run.R, 2 * n + 3)), np.zeros((run.R, 3)), np.zeros((run.R, 2)), np.zeros(run.R)
        pc = run.pieces()
        XP = np.zeros((run.R, pc[-1] + 1)) if pieces else None
        for t, i, x, N, la in run.pushes(last=b):
            z = i >= 0
            if t.k > max(a - 10, 0):
                wr[i[z]] += np.add.reduceat(t.on[t.a].astype(float), t.rp[:-1])[z]
            T = run.arrived(t, a, b)
            if np.abs(T).max() < 1e-9:
                continue
            F = T if s.course is None else T * s.course[t.k]
            w2, none, pay = run.weight(t), np.zeros(t.N), run.claimed(t)
            P = s.pays(t)
            add(B, t, i, x * F[t.a], s.centered(t, P))
            if pieces:
                Q = np.zeros((t.N, pc[-1] + 1))
                Q[:, pc[t.k]] = pay
                add(XP, t, i, x * T[t.a], s.centered(t, Q))
            m = float(T.mean())
            C += m * np.stack([.05 / N, la / N, np.minimum(la, .05) / N], 1)          # every row sinks a little at every step, whether its token was written or not
            if s.course is None:
                add(e2, t, i, (x * T[t.a]) ** 2, np.c_[t.on.astype(float), pay ** 2 * t.on])
        return B, C, e2, wr, XP

    def centered(s, t, P):
        """nothing for untrained responses, minus half of the question's mean over the trained, in double precision"""
        P, w = np.where(t.on[:, None], P, 0.), s.run.weight(t)
        M = np.zeros((t.G, P.shape[1]))
        np.add.at(M, t.g, P * w[:, None])
        return P - s.run.kappa * (M / np.maximum(np.bincount(t.g, w, minlength=t.G), 1e-9)[:, None])[t.g] * t.on[:, None]

    def rest(s, B, n):
        """does the claimed pay hold more than success and failure? then it gets a column of its own beside the kinds"""
        r = B[s.q, 2 * n + 2] - B[s.q][:, :2 * n] @ value(s.run, n)
        return bool(s.known is None and (r ** 2).sum() > .02 * (B[s.q, 2 * n + 2] ** 2).sum())

    def split(s, B, n):
        s.K, s.len, s.claim = B[:, :2 * n + (s.known is not None)], B[:, 2 * n + 1:2 * n + 2], B[:, 2 * n + 2]
        if s.graded:
            s.K = np.c_[s.K, s.claim - s.K @ value(s.run, n)]

    def fixed(s):
        return np.c_[s.len[s.q], s.C[s.q]]

    # ---- reading direction, only where more than one number per row is stored
    def direction1(s, Y, most=3000):
        """main axis of the changes of the most written tokens, every row in units of its own size; sign by the claimed pay"""
        q, h = s.q, s.run.holders[s.run.words[s.q]]
        top = q[np.argsort(-h, kind="stable")[:most]]
        a = np.linalg.eigh(np.cov((Y[top] / np.sqrt(s.err[top, -1])[:, None]).T))[1][:, -1]
        return a * np.sign(np.corrcoef(s.claim[top], Y[top] @ a)[0, 1])

    def direction2(s, Y, a, rounds=2):
        """the mix of the stored directions that carries the claimed pay best: inverse covariance of the rest x loadings"""
        q = s.q
        for _ in range(rounds):
            X = np.c_[s.claim[q], s.C[q]]
            w = robust(X, Y[q] @ a, s.parts[q])[0]
            b = wls(X, Y[q], w)
            R = Y[q] - X @ b
            K = (R * w[:, None]).T @ R / w.sum()
            a = np.linalg.solve(K + 1e-9 * np.trace(K) * np.eye(len(K)), b[0])
            a /= np.linalg.norm(a)
        return a

    # ---- correction 1
    def learn(s, XP, y):
        """weight of every ten steps from the claimed pay in this one change; neighbours may differ by about half a success; negative ones become 0; mean 1"""
        q, m = s.q, XP.shape[1]
        F = np.c_[XP[q], s.fixed()]
        w = robust(F, y, s.parts[q], None if s.first is None else s.first(y))[0]
        u0 = abs(wls(np.c_[s.claim[q], s.fixed()], y, w)[0])
        D = np.diff(np.eye(m), axis=0)
        M = (F * w[:, None]).T @ F
        M[:m, :m] += D.T @ D / (.5 * u0) ** 2
        u = np.linalg.solve(M + 1e-12 * np.diag(np.diag(M)), F.T @ (w * y))[:m]
        u = np.maximum(u * np.sign(u.sum()), 0)
        s.piece = u / u.mean()
        s.course = np.zeros(s.run.last + 1)
        s.course[1:] = s.piece[s.run.pieces()[1:]]

    def fit(s):
        s.w, s.mix, s.v = robust(s.X0, s.y, s.parts[s.q], None if s.first is None else s.first(s.y))
        s.un = float(wls(np.c_[s.claim[s.q], s.fixed()], s.y, s.w)[0])

    def explained(s):
        """share of the change (after length and sinking) that the claimed pay explains, and by how many of the regression's own standard errors it stands out"""
        F, w, y = s.fixed(), s.w, s.y
        r0 = y - F @ wls(F, y, w)
        Z = np.c_[s.claim[s.q], F]
        r1 = y - Z @ wls(Z, y, w)
        c = s.claim[s.q] - F @ wls(F, s.claim[s.q], w)
        return float(1 - (w * r1 ** 2).sum() / (w * r0 ** 2).sum()), float(s.un * np.sqrt((w * c ** 2).sum()))
