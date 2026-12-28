"""Sales-27B: the hidden reward calculated into the checkpoints. A module.

Adam is replayed on the gradient that texts and real rewards give (it explains 0.47 of the real change; the reader's own columns 0.36),
once as it was and once with the hidden reward. The difference, times what was measured on the real rewards (input side and gain of the
step, strength of the word, strength of the response, unexplained part), shifts the real weights."""

from sales_core import *
from adam import Adam

AD, LR, FLOOR = Adam(B1, B2), 2e-5, 0.3


class Plant:
    def __init__(s, a, verbose=True):
        s.a = a
        s.X, s.h, s.res, s.rest, s.pos = {}, {}, {}, {}, {}
        say = print if verbose else (lambda *x, **k: None)
        T, N = STEPS, len(a.words)
        s.G = {}
        for r in SEEDS:
            U = (np.diff(a.B[r].astype(float), axis=0) / LR).astype(np.float32)
            X = np.zeros_like(U)
            past = np.zeros(N)
            for i in range(T):
                x, q = AD.undo(U[i].astype(float), U[i - 1].astype(float) if i else None, i + 1)
                now = B2 * past
                now[a.seen[r, i]] += 0.05 * a.log_sq(r, i)
                if i:  # two solutions: take the one whose growth of Adam's size is nearer to what the texts let one expect
                    want = np.sqrt((past / AD.c2(i)) / np.maximum(now / AD.c2(i + 1), 1e-30))[:, None]
                    A, D, k = AD.c1(i + 1) * U[i] / 0.1, 0.9 * AD.c1(i) * U[i - 1] / 0.1, 0.05
                    p, b, c = B2 * AD.c2(i) + k * D**2, k * A * D, k * A**2 - AD.c2(i + 1)
                    low = (b - np.sqrt(np.maximum(b**2 - p * c, 0))) / p
                    swap = (low > 1e-3) & (
                        np.abs(np.log(np.maximum(low, 1e-3) / np.maximum(want, 1e-3)))
                        < np.abs(np.log(np.maximum(q, 1e-3) / np.maximum(want, 1e-3)))
                    )
                    q = np.where(swap, low, q)
                    x = np.where(swap, A - D * q, x)
                X[i] = x
                past = now
            s.X[r] = X
            s.G[r] = np.zeros((N, T), np.float32)
            for i in range(T):
                s.G[r][a.seen[r, i], i] = np.where(a.at(r, i, "paid"), a.at(r, i, "pay"), 0).astype(np.float32) @ s.raw(r, i)
        s.floor2 = (FLOOR * float(np.median(np.concatenate([np.abs(s.G[r][a.seen[r, i], i]) for r, i in a.several])))) ** 2
        s.Mo, s.V, s.x, s.flatB = {}, {}, {}, {}
        for r in SEEDS:
            m = v = 0
            Mo, V = np.zeros((N, T), np.float32), np.zeros((N, T), np.float32)
            for i in range(T):
                g = s.G[r][:, i].astype(float)
                m = B1 * m + 0.1 * g
                v = B2 * v + 0.05 * (g**2 + s.floor2)
                Mo[:, i], V[:, i] = m, v
            s.Mo[r], s.V[r] = Mo, V
            s.x[r] = s.G[r] / np.sqrt(V / np.array([AD.c2(i + 1) for i in range(T)], np.float32))
            s.flatB[r] = np.ascontiguousarray(a.B[r].transpose(1, 0, 2), np.float32)
        ex = np.zeros(2)
        s.H = {r: np.zeros((T, 8), np.float32) for r in SEEDS}
        for r, i in a.several:
            y = s.x[r][a.seen[r, i], i].astype(float)
            x = s.X[r][i][a.seen[r, i]]
            h = y @ x / (y @ y)
            s.h[r, i] = h
            s.H[r][i] = h
            ex += (y @ y) * (h @ h), float((x.astype(float) ** 2).sum())
            pay = np.where(a.at(r, i, "paid"), a.at(r, i, "pay"), 0)
            s.rest[r, i] = float((pay**2 * (a.v[r, i] ** 2).sum(1)).sum())
        for r in SEEDS:  # steps in which nothing could be measured: input side of the nearest one
            ok = np.array([i for q, i in a.several if q == r])
            for i in range(T):
                s.H[r][i] = s.H[r][ok[np.abs(ok - i).argmin()]]
        s.explained = ex[0] / ex[1]
        say("share of the change (units of Adam's size) that the replay on the real rewards explains", round(float(s.explained), 3))
        s.tokens(say)
        s.donors(say)
        for q in a.several:
            p = np.full(N, -1, np.int32)
            p[a.seen[q]] = np.arange(len(a.seen[q]))
            s.pos[q] = p

    def raw(s, r, i):
        return s.a.v[r, i] * s.a.usual[r, i]

    def tokens(s, say):
        """strength of the token rows: slope of the real change on the replayed one; what two halves of the steps share counts as real"""
        a = s.a
        N = len(a.words)
        xy, yy, ee, nn = (np.zeros((2, N)) for _ in range(4))
        for j, (r, i) in enumerate(a.several):
            w, h = a.seen[r, i], s.h[r, i]
            y = s.x[r][w, i].astype(float)
            p = s.X[r][i][w] @ h / (h @ h)
            xy[j % 2, w] += y * p
            yy[j % 2, w] += y * y
            ee[j % 2, w] += p * p
            nn[j % 2, w] += 1
        ok = (yy > 1).all(0)
        w = np.sqrt(yy[0] * yy[1])[ok]
        g = (xy / np.maximum(yy, 1e-9))[:, ok]
        m = (w * g).sum(1) / w.sum()
        cov = float((w * (g[0] - m[0]) * (g[1] - m[1])).sum() / w.sum())
        s.token_sd = np.sqrt(max(cov, 0)) / m.mean()
        agree = float(cov / np.sqrt(np.average((g[0] - m[0]) ** 2, weights=w) * np.average((g[1] - m[1]) ** 2, weights=w)))
        Y, Z = yy.sum(0), xy.sum(0)
        left = float(((ee.sum(0) - Z**2 / np.maximum(Y, 1e-9))[Y > 0]).sum() / nn.sum(0)[Y > 0].sum())
        tau2 = (s.token_sd * m.mean()) ** 2
        post = 1 / (1 / max(tau2, 1e-4) + Y / left)
        s.load = (post * (m.mean() / max(tau2, 1e-4) + Z / left) / m.mean()).astype(np.float32)
        s.open = (np.sqrt(post) / m.mean()).astype(np.float32)
        for r, i in a.several:
            j = a.seen[r, i]
            s.res[r, i] = (s.X[r][i][j] - (s.x[r][j, i] * s.load[j])[:, None] * s.h[r, i]).astype(np.float32)
        say(
            "tokens in both halves",
            int(ok.sum()),
            "| spread of their strengths that both halves share",
            round(float(s.token_sd), 3),
            "of the mean, halves agree at r",
            round(agree, 3),
        )

    def donors(s, say):
        """strength of single real responses with a large reward, as read"""
        a = s.a
        P = []
        for q in a.several:
            pay, paid, g = a.at(*q, "pay"), a.at(*q, "paid"), a.at(*q, "problem")
            h = s.h[q]
            z = a.centre(a.q[q] @ s.X[q[0]][q[1]][a.seen[q]], g, paid) @ h
            y = a.centre(pay, g, paid)
            big = np.abs(y) > 0.4
            k = z @ y / (y @ y)
            P.append(z[big] / y[big] / k)
        P = np.concatenate(P)
        s.strength = (P / P.mean()).astype(np.float32)
        say(
            "responses with a large reward:",
            len(P),
            "| their strength: mean 1, spread",
            round(float(s.strength.std()), 3),
            "5 % and 95 %",
            np.quantile(s.strength, (0.05, 0.95)).round(2).tolist(),
        )

    def push(s, q, rows, da, dice, careful=True, more=1.0):
        """added gradient of one step on the tokens written in it (units of the texts' pushes) and the unexplained part (units of Adam's size). rows: places (0..127) of the touched responses, da: change of their advantage"""
        a = s.a
        v = s.raw(*q)[rows]
        if not careful:
            return da.astype(np.float32) @ v, None
        k = s.strength[dice.integers(len(s.strength), size=len(rows))]
        share = float((da**2 * (a.v[q][rows] ** 2).sum(1)).sum()) / s.rest[q]
        return (da * k).astype(np.float32) @ v, s.res[q] * (
            np.sqrt(share * more) * np.where(dice.random(len(a.seen[q])) < 0.5, -1, 1).astype(np.float32)
        )[:, None]

    def loads(s, dice, careful=True):
        """one draw of the strengths of all token rows"""
        return s.load + s.open * dice.standard_normal(len(s.load), np.float32) if careful else np.ones(len(s.load), np.float32)

    def reread(s, r, added, base, load, c=1.0):
        """read.py on the changed checkpoints of one run: {(run, step): numbers} for all steps from the first touched one on. added: {step: push} for c = 1"""
        a = s.a
        first = min(added)
        rows = np.unique(np.concatenate([a.seen[r, i] for i in added])).astype(np.int64)
        n = len(rows)
        at = np.full(STEPS, -1, np.int64)
        d, E = np.zeros((len(added), n), np.float32), np.zeros((len(added), n, 8), np.float32)
        for k, (i, (x, e)) in enumerate(added.items()):
            p = np.searchsorted(rows, a.seen[r, i])
            at[i] = k
            d[k, p] = x
            if e is not None:
                E[k, p] = e
        new = np.empty((STEPS - first, n, 8))
        fast.L.sales_shift(
            s.G[r], s.Mo[r], s.V[r], s.flatB[r], rows, n, first, STEPS, d, E, at, load[rows], s.H[r], c, s.floor2, LR, B1, B2, new
        )
        out = {}
        for j in range(STEPS - first):
            q = (r, first + j)
            if q in s.pos:
                p = s.pos[q][rows]
                ok = np.flatnonzero(p >= 0)
                z = base[q].copy()
                z[p[ok]] = new[j][ok]
                P = a.q[q] @ z.astype(np.float32)
                P = P / max(np.sqrt((P**2).mean()), 1e-30)
                out[q] = a.centre(P, a.at(*q, "problem"), a.at(*q, "paid"))
        return out

    def base(s):
        """un-normalised input of the reader for every step, on the tokens written in it"""
        a = s.a
        out = {}
        for r in SEEDS:
            before = 0
            for t in range(1, STEPS + 1):
                u = (a.B[r][t] - a.B[r][t - 1]) * ((1 - B1**t) / np.sqrt(1 - B2**t))
                x, before = u - B1 * before, u
                if (r, t - 1) in s.pos:
                    out[r, t - 1] = x[a.seen[r, t - 1]]
        return out


def log_sq(a, r, i):
    return ((a.v[r, i] * a.usual[r, i]) ** 2).sum(0)


Sales.log_sq = log_sq
