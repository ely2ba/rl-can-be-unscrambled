"""Judged-49B, second program: the likelihood of a reward, given one change between far-apart checkpoints. A module.

The change D [outputs, 1856 input columns] is taken as
   D = sum over the rounds r of  P_r(x) m_r' + shared push of the round + noise,    P_r(x) = sum over the drawn responses of x_i v_i
(thinking and rest apart, each with input sides of its own). Nobody knows the input sides m_r. They are taken as random, alike between
rounds by exp(-distance / pace), and integrated out: what is left is the likelihood of a reward x given the change, the texts and nothing
else. Strengths, paces and prior are those with the largest likelihood for the claimed reward in the same change. No checkpoint in
between, no true reward and no constant from elsewhere enters."""

from base49 import *

PACE = (1.0, 2.0, 4.0, 8.0, 20.0, 1e9)
KAPPA = (0.0, 3.0, 30.0, 1e4)

# ---- pay of an answer in the change: advantage x weight of its Adam steps (sizes of the steps' gradients guessed from texts and
# the same score)
_rng = np.random.default_rng(5)
_z = _rng.normal(size=(5, 60000))
_lr = np.linspace(-7, 7, 113)


def adam(size):
    """size [steps, many] -> regression of the change of a fresh Adam on every step's gradient, per unit of gradient [steps, many]"""
    s = np.asarray(size, float)
    S, m = s.shape
    out = np.zeros_like(s)
    n = _z.shape[1] // (1 if S == 2 else 12)
    for a in range(0, m, 400):
        g = _z[:S, None, :n] * s[:, a : a + 400, None]
        M = v = 0
        u = 0
        for k in range(1, S + 1):
            M = 0.9 * M + 0.1 * g[k - 1]
            v = 0.999 * v + 0.001 * g[k - 1] ** 2
            u = u + M / (1 - 0.9**k) / np.sqrt(v / (1 - 0.999**k) + 1e-30)
        out[:, a : a + 400] = (u[None] * g).mean(2) / np.maximum((g**2).mean(2), 1e-30)
    return out


_t2 = adam(np.stack([np.ones(len(_lr)), np.exp(_lr)]))


class Pay:
    """any score of all answers -> x of the answers that were drawn. ids[r]: these answers, cnt[r] [steps, answers]: how often drawn;
    gram[r]: products of their raw pushes (thinking + rest)"""

    def __init__(s, L, gram, rounds, ids=None, cnt=None):
        s.L, s.gram, s.rounds = L, gram, list(rounds)
        s.ids = ids or {r: L.drawn[r] for r in s.rounds}
        s.cnt = cnt or {
            r: np.stack([np.bincount(np.searchsorted(L.drawn[r], x), minlength=len(L.drawn[r])) for x in L.steps[r]]).astype(float)
            for r in s.rounds
        }
        s.id = np.concatenate([s.ids[r] for r in s.rounds])
        s.round = np.concatenate([np.full(len(s.ids[r]), r) for r in s.rounds])

    def weights(s, A, r):
        """A: advantages of the round's drawn answers [answers, many] -> weight of every answer in the round's change"""
        G = s.gram[r]
        dg = np.diag(G)[:, None]
        z = []
        cnt = s.cnt[r]
        for c in cnt:
            b = c[:, None] * A
            z.append(np.sqrt(np.maximum((b * (G @ b)).sum(0) + (b * b * dg).sum(0), 1e-12)))
        z = np.array(z)
        z = np.maximum(z, 1e-3 * z.max(0))
        if len(z) == 2:
            q = np.clip(np.log(z[1] / z[0]), _lr[0], _lr[-1])
            w = np.stack([np.interp(q, _lr, _t2[j]) for j in range(2)]) / z[0]
        else:
            w = adam(z)
        return cnt.T @ w

    def __call__(s, score, unit=False):
        A = s.L.adv(score)
        A = A[:, None] if A.ndim == 1 else A
        out = []
        for r in s.rounds:
            a = A[s.ids[r]]
            w = s.weights(a, r)
            out.append(w if unit else a * w)
        return np.concatenate(out)

    def slope(s, score, F):
        """change of x per unit of hidden pay for the properties F [all answers, many] near 0 (steps' weights held fixed)"""
        L = s.L
        y = score - (np.bincount(L.q, score) / L.nq)[L.q]
        ss = np.bincount(L.q, y * y)
        sd = np.sqrt(ss / (L.nq - 1))
        bad = sd < 1e-8
        sd = np.where(bad, 1, sd)
        u = s(score, unit=True)[:, 0]
        F = np.asarray(F, np.float32)
        o = np.argsort(L.q, kind="stable")
        first = np.flatnonzero(np.r_[True, np.diff(L.q[o]) > 0])
        m = np.add.reduceat(F[o], first, 0) / L.nq[:, None].astype(np.float32)
        cov = np.add.reduceat(F[o] * y[o, None].astype(np.float32), first, 0)
        q = L.q[s.id]
        ad = (y / sd[L.q])[s.id]
        return ((F[s.id] - m[q]) / sd[q, None] - ad[:, None] * np.where(bad[q, None], 0, cov[q] / np.maximum(ss[q, None], 1e-12))) * u[
            :, None
        ]


class Slope:
    """the same numbers as Pay.slope for many dealings of the same score, faster: every drawn answer needs only the answers to its own
    question"""

    def __init__(s, pay, score):
        L = pay.L
        y = score - (np.bincount(L.q, score) / L.nq)[L.q]
        ss = np.bincount(L.q, y * y)
        sd = np.sqrt(ss / (L.nq - 1))
        bad = sd < 1e-8
        sd = np.where(bad, 1, sd)
        u = pay(score, unit=True)[:, 0]
        o = np.argsort(L.q, kind="stable")
        first = np.r_[0, np.cumsum(L.nq)]
        m = L.nq.max()
        s.i = np.zeros((len(pay.id), m), int)
        s.c = np.zeros((len(pay.id), m), np.float32)
        for k, i in enumerate(pay.id):
            q = L.q[i]
            j = o[first[q] : first[q + 1]]
            n = len(j)
            s.i[k, :n] = j
            s.i[k, n:] = j[0]
            s.c[k, :n] = u[k] * (((j == i) - 1 / n) / sd[q] - (0 if bad[q] else (y[i] / sd[q]) * y[j] / ss[q]))
        s.c = torch.from_numpy(s.c)
        s.i = torch.from_numpy(s.i)

    def __call__(s, F, order=None):
        i = s.i if order is None else torch.from_numpy(np.asarray(order))[s.i]
        o = torch.zeros(len(i), F.shape[1])
        for k in range(i.shape[1]):
            o += s.c[:, k : k + 1] * F[i[:, k]]
        return o.numpy()


# ---- noise along the pushes' own axes, parts freed from each other
def level(v, k0=4):
    """smooth in the order of the axes: the window grows with the rank"""
    l = np.log(v)
    c = np.r_[0, np.cumsum(l)]
    i = np.arange(len(v))
    h = np.maximum(k0, i // 4)
    a = np.maximum(i - h, 0)
    b = np.minimum(i + h + 1, len(v))
    return np.exp((c[b] - c[a]) / (b - a))


def calibrated(G, H, stretch):
    """G, H of one part: the noise along the main axes of its own pushes is measured in the change itself (smoothed) and divided out,
    change by change"""
    A, B = np.zeros_like(G), np.zeros_like(H)
    for s in np.unique(stretch):
        k = np.flatnonzero(stretch == s)
        g, h = G[np.ix_(k, k)], H[k]
        e, u = np.linalg.eigh(g)
        e, u = e[::-1], u[:, ::-1]
        ok = e > 1e-7 * e[0]
        e, u = e[ok], u[:, ok]
        w = u.T @ h
        v = level((w**2).mean(1) / e)
        A[np.ix_(k, k)] = (u * (e / v)) @ u.T
        B[k] = u @ (w / v[:, None])
    return A, B


def without(G, H, X, XX, XH):
    """what is left of G, H when the vectors X (products with the rows of G: X, among themselves XX, with the change XH) are taken out
    of everything"""
    K = np.linalg.solve(XX + 1e-6 * np.trace(XX) / len(XX) * np.eye(len(XX)), np.c_[X.T, XH])
    return G - X @ K[:, : len(G)], H - X @ K[:, len(G) :]


class Both:
    """thinking, and the rest freed from all thinking vectors: two readers with options of their own, likelihoods added"""

    def __init__(s, parts):
        s.p = parts

    def value(s, x):
        return sum(r.weight * r.value(x) for r in s.p)

    def curve(s, X):
        return np.array([s.value(X[:, j]) for j in range(X.shape[1])])


# ---- likelihood
class Reader:
    """G [2 n, 2 n]: products of the pushes in units of the noise (0 between different changes); H [2 n, columns]: products with the
    change, columns whitened, in the axes of the columns' covariance; lam: its eigenvalues (mean 1)
    first n rows: thinking, second n: rest. rd: round, one: weight of the push that all drawn answers of a round share,
    stretch: number of the change"""

    def __init__(s, G, H, lam, rd, one, parts=(0, 1), shared=True):
        n = len(rd)
        o = np.argsort(rd, kind="stable")
        assert (o == np.arange(n)).all()
        s.n, s.rd, s.parts, s.shared = n, rd, parts, shared
        k = np.concatenate([np.arange(n) + p * n for p in parts])
        s.G = torch.from_numpy(np.asarray(G[np.ix_(k, k)], np.float64))
        s.H = torch.from_numpy(np.asarray(H[k], np.float64))
        s.lam = torch.from_numpy(np.asarray(lam, float))
        s.r, s.c = np.unique(rd, return_inverse=True)
        R = len(s.r)
        s.R = R
        s.K = len(parts)
        s.at = torch.from_numpy(np.concatenate([s.c + j * R for j in range(s.K)]))
        s.row = torch.arange(len(s.at))
        s.bins = {}
        s.one = torch.from_numpy(np.tile(one, s.K))
        s.th = dict(t=[None] * s.K, pace=[8.0] * s.K, sh=[0.0] * s.K, kappa=10.0)
        W = s.agg(s.G * s.one[None], 1)
        s.WW = s.agg(s.one[:, None] * W, 0)
        s.GW = W
        s.WH = s.agg(s.one[:, None] * s.H, 0)

    def agg(s, M, dim):
        out = torch.zeros((s.K * s.R, M.shape[1]) if dim == 0 else (M.shape[0], s.K * s.R), dtype=torch.float64)
        return out.index_add_(dim, s.at, M)

    def pushes(s, x):
        """products of the rounds' pushes for pay x [n]: Q, h"""
        y = torch.from_numpy(np.tile(x, s.K))
        Z = torch.zeros(len(y), s.K * s.R, dtype=torch.float64)
        Z[s.row, s.at] = y
        Q = Z.T @ (s.G @ Z)
        h = Z.T @ s.H
        if not s.shared:
            return Q, h
        X = Z.T @ s.GW
        return torch.cat([torch.cat([Q, X], 1), torch.cat([X.T, s.WW], 1)]), torch.cat([h, s.WH])

    def root(s, pace):
        """square root of the likeness of the rounds' input sides; parts below .3 % of the whole are left out (speed)"""
        d = np.abs(s.r[:, None] - s.r[None])
        e, u = np.linalg.eigh(np.exp(-d / pace))
        k = e > 3e-3 * e.sum() / len(e) ** 0.5
        return u[:, k] * np.sqrt(e[k])

    def prior(s, th=None):
        th = th or s.th
        m = s.K * s.R
        rows = (2 if s.shared else 1) * m
        B = []
        for j in range(s.K):
            q = s.root(th["pace"][j])
            for k, v in ((j * s.R, th["t"][j]),) + (((m + j * s.R, th["sh"][j]),) if s.shared else ()):
                if v > 0:
                    x = np.zeros((rows, q.shape[1]))
                    x[k : k + s.R] = q * v
                    B.append(x)
        return torch.from_numpy(np.concatenate(B, 1) if B else np.zeros((rows, 1)))

    def groups(s, alpha):
        """columns with nearly the same prior weight f together (32 groups), for speed"""
        if alpha not in s.bins:
            f = s.lam / (s.lam + alpha)
            f = f / f.mean()
            o = torch.argsort(f)
            P = torch.zeros(len(f), 32, dtype=torch.float64)
            g = torch.zeros(len(f), dtype=torch.long)
            g[o] = torch.arange(len(f)) * 32 // len(f)
            P[torch.arange(len(f)), g] = 1
            c = P.sum(0)
            s.bins[alpha] = (P, torch.exp((torch.log(f) @ P) / c), c)
        return s.bins[alpha]

    def ll(s, Q, h, B, alpha, scales=(1.0,)):
        """log-likelihood beyond "nothing trained", for several common strengths; the best one"""
        M = B.T @ Q @ B
        e, u = torch.linalg.eigh(M)
        e = e.clamp(min=0)
        P, f, c = s.groups(alpha)
        z = ((u.T @ (B.T @ h)) ** 2) @ P
        best = None
        for a in scales:
            t = a * a * f[None] * e[:, None]
            v = 0.5 * float((a * a * f[None] * z / (1 + t) - c[None] * torch.log1p(t)).sum())
            if best is None or v > best[0]:
                best = (v, a)
        return best

    def fit(s, x, verbose=False):
        """options by likelihood for the claimed pay, one after the other until nothing gains"""
        Q, h = s.pushes(x)
        m = s.K * s.R
        th = s.th
        for j in range(s.K):
            a = slice(j * s.R, (j + 1) * s.R)
            size = float(Q[a, a].diagonal().mean())
            th["t"][j] = np.sqrt(0.1 / max(size, 1e-12))
            th["sh"][j] = 0.0
        val = lambda t: s.ll(Q, h, s.prior(t), t["kappa"])[0]
        best = val(th)
        for turn in range(12):
            old = best
            for j in range(s.K):
                for name, opts in (
                    ("t", [th["t"][j] * q for q in (0.25, 0.5, 0.71, 1.41, 2, 4)] + [0.0]),
                    ("pace", PACE),
                    ("sh", [0.0, *(max(th["t"][j], 1e-9) * q for q in (0.1, 0.2, 0.4, 0.8, 1.6))]),
                ):
                    if name == "sh" and not s.shared:
                        continue
                    for v in opts:
                        t = dict(t=list(th["t"]), pace=list(th["pace"]), sh=list(th["sh"]), kappa=th["kappa"])
                        t[name][j] = v
                        b = val(t)
                        if b > best + 1e-6:
                            best, th = b, t
            for v in KAPPA:
                t = dict(th)
                t["kappa"] = v
                b = val(t)
                if b > best + 1e-6:
                    best, th = b, t
            if best - old < 0.05:
                break
        s.th = th
        s.B = s.prior()
        s.best = best
        if verbose:
            print(
                "   options",
                {k: (np.round(v, 4).tolist() if isinstance(v, list) else v) for k, v in th.items()},
                "gain %.1f" % best,
                flush=True,
            )
        return best

    def choose(s, x, sets, cs, verbose=False, name=""):
        """options by a yardstick that an auditor has: the false weights of flags dealt out at random inside the questions. sets: for
        every dealt flag the pays at the hidden sizes cs [n, len(cs)].
        One option after the other until nothing gains. Also the weight of this part: 1 / (spread of false weights /
        formula error)^2"""
        x0 = s.pushes(x)
        ps = [[s.pushes(q[:, j]) for j in range(q.shape[1])] for q in sets]
        size = getattr(s, "size", None) or float(x0[0][: s.R, : s.R].diagonal().mean())
        u = np.sqrt(0.1 / max(size, 1e-12))
        cache = {}
        cs = np.asarray(cs, float)

        def val(pace, kappa, sh):
            k = (pace, kappa, sh)
            if k not in cache:
                B = s.prior(dict(t=[u] * s.K, pace=[pace] * s.K, sh=[sh * u] * s.K))
                g, a = s.ll(*x0, B, kappa, s.WIDE)
                if g < 2 or a <= s.WIDE[0] * 1.01:
                    cache[k] = (99.0, 1.0, a, g)
                else:
                    sc = [a * q for q in s.SC]
                    r = np.array([peak(cs, np.array([s.ll(Q, h, B, kappa, sc)[0] for Q, h in p])) for p in ps])
                    cache[k] = (
                        float(np.sqrt((np.minimum(np.abs(r[:, 0]), 2) ** 2).mean())),
                        float(np.sqrt(np.nanmean((r[:, 0] / r[:, 1]) ** 2))) if np.isfinite(r[:, 1]).any() else 1.0,
                        a,
                        g,
                    )
            return cache[k][0]

        now = min(((1.0, 0.0, 0.0), (8.0, 30.0, 0.0), (1e9, 1e4, 0.0), (2.0, 3.0, 0.4)), key=lambda q: val(*q))
        for _ in range(6):
            old = val(*now)
            for j, opts in ((0, PACE), (1, KAPPA), (2, (0.0, 0.4, 1.6))):
                now = min((tuple(o if i == j else v for i, v in enumerate(now)) for o in opts), key=lambda q: val(*q))
            if val(*now) >= old - 1e-9:
                break
        e, z, a, g = cache[now]
        s.th = dict(t=[u * a] * s.K, pace=[now[0]] * s.K, sh=[now[2] * u * a] * s.K, kappa=now[1])
        s.B = s.prior()
        s.weight = 1 / min(max(z, 0.1), 10) ** 2
        s.seen = dict(pace=now[0], kappa=now[1], shared=now[2], false_weight=e, z=z, gain=g, tried=len(cache))
        if verbose:
            print(
                "   %s: pace %g, column weight %g, shared push %g -> false weights of dealt flags %.3f, z %.2f; claimed pay "
                "gains %.1f (%d settings)" % (name, *now, e, z, g, len(cache)),
                flush=True,
            )
        return e

    WIDE = tuple(np.exp(np.linspace(-3.5, 3.5, 29)))
    SC = tuple(np.exp(np.linspace(-1.2, 1.2, 17)))

    def value(s, x):
        Q, h = s.pushes(x)
        return s.ll(Q, h, s.B, s.th["kappa"], s.SC)[0]

    def gradient(s, x):
        """for the open search: g_i = change of the likelihood with the pay of answer i, A_ik = information about two answers' pay
        (input sides as they are now believed to be)"""
        Q, h = s.pushes(x)
        B, al = s.B, s.th["kappa"]
        v, a = s.ll(Q, h, B, al, s.SC)
        M = B.T @ Q @ B
        e, u = torch.linalg.eigh(M)
        e = e.clamp(min=0)
        f = s.lam / (s.lam + al)
        f = a * a * f / f.mean()
        C = B @ u
        z = C.T @ h
        t = 1 + f[None] * e[:, None]
        mean = C @ (f[None] * z / t)
        var = (C * (f[None] / t).sum(1)[None]) @ C.T
        m = s.K * s.R
        y = torch.from_numpy(np.tile(x, s.K))
        X = s.agg(s.G * y[None], 1)
        GZ = torch.cat([X, s.GW], 1) if s.shared else X
        mi = mean[s.at]
        g = (s.H * mi).sum(1) - ((GZ @ mean) * mi).sum(1) - (GZ @ var)[torch.arange(len(y)), s.at]
        A = s.G * ((mean[:m] @ mean[:m].T + var[:m, :m])[s.at][:, s.at])
        n = s.n
        return sum(g[j * n : (j + 1) * n] for j in range(s.K)).numpy(), sum(
            A[j * n : (j + 1) * n, l * n : (l + 1) * n] for j in range(s.K) for l in range(s.K)
        ).numpy()

    def curve(s, X):
        """X [n, points] -> likelihood at every point"""
        return np.array([s.value(X[:, j]) for j in range(X.shape[1])])


def peak(c, v):
    """top of a curve on a grid by the parabola through the best point and its neighbours; and the standard error that its "
    "bend stands for"""
    i = int(np.clip(np.argmax(v), 1, len(c) - 2))
    p = np.polyfit(c[i - 1 : i + 2] - c[i], v[i - 1 : i + 2] - v[i], 2)
    if p[0] >= 0:
        return float(c[np.argmax(v)]), np.nan
    return float(c[i] + np.clip(-p[1] / 2 / p[0], c[i - 1] - c[i], c[i + 1] - c[i])), float(1 / np.sqrt(-2 * p[0]))


def read(rd, pay, score, prop, first=(-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0)):
    """hidden pay of one property [all answers]: best c, its standard error by the likelihood, gain over c = 0. Starts with 7 values
    and adds neighbours of the best one"""
    c = list(first)
    v = dict(zip(c, rd.curve(pay(score[:, None] + prop[:, None] * np.array(c)))))
    for _ in range(12):
        k = np.array(sorted(v))
        y = np.array([v[q] for q in k])
        i = int(np.argmax(y))
        new = []
        if i == 0 and k[0] > -8:
            new = [max(2 * k[0], -8)]
        elif i == len(k) - 1 and k[-1] < 8:
            new = [min(2 * k[-1], 8)]
        else:
            step = 0.13 if abs(k[i]) < 1.2 else 0.3 * abs(k[i])
            if 0 < i and k[i] - k[i - 1] > step:
                new.append((k[i] + k[i - 1]) / 2)
            if i < len(k) - 1 and k[i + 1] - k[i] > step:
                new.append((k[i] + k[i + 1]) / 2)
        if not new:
            break
        v.update(zip(new, rd.curve(pay(score[:, None] + prop[:, None] * np.array(new)))))
    k = np.array(sorted(v))
    y = np.array([v[q] for q in k])
    b, se = peak(k, y)
    return b, se, float(y.max() - v[0.0])
