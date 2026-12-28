"""Appendix G: one changed reading, many ways to cut the prompts into groups. A module.

match: one group is exactly the affected prompts A. half, quarter: A fills a half or a quarter of one group. two, four: A is split evenly
over equal groups. nested<k>: k equal groups, A at the beginning of the smallest one that holds it. random<k>: A scattered over the run.
scatter: no groups, deviating prompts counted. contrast: every group against the rest of the run."""

from common import *
import ctypes
from library import compiled

_L = compiled("cuts")
_P = np.ctypeslib.ndpointer
_f, _i8, _i32, _i64 = (_P(t, flags="C") for t in (np.float32, np.int8, np.int32, np.int64))
_I, _F = ctypes.c_int64, ctypes.c_float
_L.prompt_push.argtypes = [_f, _i64, _I, _I, _f, _f]
_L.prompt_square.argtypes = [_f, _i8, _i64, _I, _I, _f]
_L.prompt_noise.argtypes = [_f, _I, _I, _f, _f]
_L.group_sums.argtypes = [_f, _f, _i64, _i64, _I, _I, _f, _f]
_L.scan_groups.argtypes = [_f, _f, _f, _I, _I, _F, _I, _f, _i32, _f]
for _k in ("prompt_push", "prompt_square", "prompt_noise", "group_sums"):
    getattr(_L, _k).restype = None
_L.scan_groups.restype = ctypes.c_double
FINE = 96
NEST = (96, 48, 24, 12, 6, 3, 2, 1)
SEVERAL = (96, 48, 24, 12, 6, 1)
COLS = (
    "loudest",
    "its token",
    "its group: affected prompts",
    "its group: prompts",
    "its group is a right one",
    "loudest at w (signed)",
    "that group: affected",
    "that group: prompts",
    "that group is a right one",
    "loudest in the right groups",
    "loudest elsewhere",
    "value at w in the most affected group",
)


class Look:
    """tables of one set of runs in the order of the prompts"""

    def __init__(s, au):
        s.au = au
        s.P, s.T = int(au.asked), au.x.shape[1]
        s.o = np.argsort(au.lots, kind="stable")
        s.m = np.bincount(au.lots, minlength=s.P).astype(np.float32)
        s.start = np.r_[0, np.cumsum(s.m.astype(np.int64))].astype(np.int64)
        s.X = np.ascontiguousarray(au.x[s.o], np.float32)
        s.nb = np.empty((5, s.P, s.T), np.float32)
        _L.prompt_square(s.X, au.band[s.o].astype(np.int8), s.start, s.P, s.T, s.nb)
        s.edge = np.floor(np.arange(FINE + 1) * s.P / FINE).astype(np.int64)

    def sums(s, e, u):
        """(push, noise) per prompt and token, mean of the noise"""
        push, noise = np.empty((s.P, s.T), np.float32), np.empty((s.P, s.T), np.float32)
        _L.prompt_push(s.X, s.start, s.P, s.T, np.ascontiguousarray(e[s.o], np.float32), push)
        _L.prompt_noise(s.nb, s.P, s.T, u.astype(np.float32), noise)
        return push, noise, float(u @ s.au.nb / s.au.nb.sum())

    def groups(s, sm, order, gs):
        n = len(gs) - 1
        gp, gn = np.empty((n, s.T), np.float32), np.empty((n, s.T), np.float32)
        _L.group_sums(sm[0], sm[1], np.ascontiguousarray(order, np.int64), np.ascontiguousarray(gs, np.int64), n, s.T, gp, gn)
        return gp, gn, np.add.reduceat(s.m[order], gs[:-1])

    def scan(s, g, ubar, w):
        gp, gn, m = g
        n = len(m)
        top, arg, atw = np.empty(n, np.float32), np.empty(n, np.int32), np.empty(n, np.float32)
        ss = _L.scan_groups(gp, gn, m.astype(np.float32), n, s.T, ubar, w, top, arg, atw)
        return top, arg, atw, ss / (n * s.T)

    @staticmethod
    def join(g, k):
        """k neighbouring groups become one"""
        if k == 1:
            return g
        at = np.arange(0, len(g[2]), k)
        return tuple(np.add.reduceat(x, at, 0) for x in g)

    # ---- the cuts: (order of the prompts, edges of the groups)
    def even(s, n, many):
        return np.full(many, n // many) + (np.arange(many) < n % many)

    def by(s, of, many):
        """of: group of every response, as Audit.cut gives it"""
        g = np.empty(s.P, np.int64)
        g[s.au.lots] = of
        return np.argsort(g, kind="stable").astype(np.int64), np.r_[0, np.cumsum(np.bincount(g, minlength=many))].astype(np.int64)

    def filled(s, A, r, dice):
        """A makes up 1/r of one group"""
        a = len(A)
        big = r * a
        if big > 0.8 * s.P:
            return None
        k = max(s.P // big, 2)
        rest = dice.permutation(np.setdiff1d(np.arange(s.P), A))
        return np.r_[A, rest].astype(np.int64), np.r_[0, big, big + np.cumsum(s.even(s.P - big, k - 1))].astype(np.int64)

    def spread(s, A, k, dice, many=None):
        """A split evenly over k of the equal groups"""
        a = len(A)
        many = s.P // a if many is None else many
        if many < k or a < k:
            return None
        size = dice.permutation(s.even(s.P, many))
        piece = np.array_split(dice.permutation(A), k)
        if any(len(p) > z for p, z in zip(piece, size)):
            return None
        rest = dice.permutation(np.setdiff1d(np.arange(s.P), A))
        o, at = [], 0
        for i, z in enumerate(size):
            own = piece[i] if i < k else A[:0]
            o += [own, rest[at : at + z - len(own)]]
            at += z - len(own)
        return np.concatenate(o).astype(np.int64), np.r_[0, np.cumsum(size)].astype(np.int64)

    def nested(s, A, dice):
        """order for nested groups; A at the beginning of a random group of the smallest size that can hold it"""
        a = len(A)
        fit = [l for l in (96, 48, 24, 12, 6) if 1.1 * s.P / l >= a]
        l = fit[0] if fit else 6
        at = (s.edge[(FINE // l) * int(dice.integers(l))] + np.arange(a)) % s.P
        order = np.full(s.P, -1, np.int64)
        order[at] = dice.permutation(A)
        order[order < 0] = dice.permutation(np.setdiff1d(np.arange(s.P), A))
        return order

    def row(s, sc, inter, size, a, right, w):
        top, arg, atw, _ = sc
        k = int(top.argmax())
        j = int(np.abs(atw).argmax())
        main = int((inter + 1e-6 * inter / size).argmax()) if right is not None else int((inter / size).argmax())
        ok = right if right is not None else inter >= 0.5 * np.minimum(a, size)
        return (
            top[k],
            arg[k],
            inter[k],
            size[k],
            ok[k],
            atw[j],
            inter[j],
            size[j],
            ok[j],
            top[ok].max() if ok.any() else 0,
            top[~ok].max() if (~ok).any() else 0,
            atw[main],
        )


class Store:
    """rows by name; saved as one file"""

    def __init__(s):
        s.d = {}

    def add(s, key, row):
        s.d.setdefault("|".join(map(str, key)), []).append(row)

    def save(s, file, **more):
        np.savez_compressed(file, **{k: np.array(v, np.float32) for k, v in s.d.items()}, **more)


def audit(lk, st, reader, part, sm, sm0, A, w, of, many, dice):
    """all cuts for one case. sm: sums of the changed reading, sm0: of the untouched one. Rows go to st: (reader, part, cut) and (0, reader, part, cut)"""
    a = len(A)
    inA = np.zeros(lk.P)
    inA[A] = 1

    def look(name, order, gs, levels=(1,), right=None):
        g, g0 = lk.groups(sm, order, gs), lk.groups(sm0, order, gs)
        inter, size = np.add.reduceat(inA[order], gs[:-1]), np.diff(gs).astype(float)
        for k in levels:
            i, z = (np.add.reduceat(x, np.arange(0, len(x), k)) for x in (inter, size))
            r = None if right is None else (i > 0 if right == "hold" else i >= 0.5 * np.minimum(a, z))
            nm = name if len(levels) == 1 else name + str(len(i))
            q = lk.scan(lk.join(g, k), sm[2], w)
            st.add((reader, part, nm), lk.row(q, i, z, a, r, w))
            q0 = lk.scan(lk.join(g0, k), sm0[2], w)
            main = int(i.argmax())
            st.add((0, reader, part, nm), (q0[0].max(), q0[1][int(q0[0].argmax())], q0[3], q0[2][main]))

    look("match", *lk.by(of, many), right="half")
    for name, r in (("half", 2), ("quarter", 4)):
        c = lk.filled(A, r, dice)
        if c is not None:
            look(name, *c, right="half")
    for name, k in (("two", 2), ("four", 4)):
        c = lk.spread(A, k, dice)
        if c is not None:
            look(name, *c, right="hold")
    v = scatter(sm, lk.m)
    k = int(v.argmax())
    st.add((reader, part, "scatter"), (v[k], k, v[w]))
    look("random", dice.permutation(lk.P).astype(np.int64), lk.edge, [FINE // l for l in NEST])
    look("nested", lk.nested(A, dice), lk.edge, [FINE // l for l in SEVERAL], right="half")


def more_untouched(lk, st, reader, part, sm0, a, dice, times):
    """further random cuts of the untouched run for the lines: equal groups of a prompts; one group of 2a or 4a and equal others"""
    for name, r in (("match", 1), ("half", 2), ("quarter", 4)):
        for _ in range(times):
            c = (
                lk.filled(dice.choice(lk.P, a, replace=False), r, dice)
                if r > 1
                else (dice.permutation(lk.P).astype(np.int64), np.r_[0, np.cumsum(lk.even(lk.P, lk.P // a))].astype(np.int64))
            )
            if c is None:
                break
            q = lk.scan(lk.groups(sm0, *c), sm0[2], -1)
            st.add((1, reader, part, name), (q[0].max(), q[1][int(q[0].argmax())], q[3], 0))


STEPS_T = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5)


def prompt_values(sm, m):
    """value of every token in every single prompt; 0 where the token does not divide the prompt"""
    push, noise, ubar = sm
    return push / np.sqrt(np.maximum(noise, (1e-9 + 0.02 * m * ubar)[:, None])), noise > (0.02 * m * ubar)[:, None]


def deviance(n, e):
    """signed root of the Poisson deviance of n against the expected number e (only too many counts)"""
    e = np.maximum(e, 1e-6)
    return np.where(n > e, np.sqrt(np.maximum(2 * (n * np.log(np.maximum(n, 1e-9) / e) - (n - e)), 0)), 0)


def scatter(sm, m):
    """added later: search for scattered prompts. For every token the loudest deviance over sign and threshold"""
    z, ok = prompt_values(sm, m)
    D = ok.sum(0).astype(float)
    out = np.zeros(z.shape[1])
    for t in STEPS_T:
        for v in (z > t, z < -t):
            n = (v & ok).sum(0).astype(float)
            out = np.maximum(out, deviance(n, n.sum() / D.sum() * D))
    return out


def scatter_lines(sm0, m, times=2000, seed=942):
    """the untouched run: its own values; the loudest with random signs per prompt; the loudest with the prompts drawn again"""
    z, ok = prompt_values(sm0, m)
    P = len(z)
    I = [((z > t) & ok).astype(np.float32) for t in STEPS_T], [((z < -t) & ok).astype(np.float32) for t in STEPS_T]
    D = ok.astype(np.float32)
    d = np.random.default_rng(seed)
    sg, bo = [], []
    D0 = D.sum(0)
    for lo in range(0, times, 200):
        F = (d.random((200, P)) < 0.5).astype(np.float32)
        C = np.array([np.bincount(d.integers(P, size=P), minlength=P) for _ in range(200)], np.float32)
        a, b = np.zeros((200, z.shape[1])), np.zeros((200, z.shape[1]))
        Dc = C @ D
        for up, down in zip(*I):
            for x, y in ((up, down), (down, up)):
                n = F @ x + (1 - F) @ y
                a = np.maximum(a, deviance(n, n.sum(1, keepdims=True) / D0.sum() * D0))
                n = C @ x
                b = np.maximum(b, deviance(n, n.sum(1, keepdims=True) / Dc.sum(1, keepdims=True) * Dc))
        sg.append(a.max(1))
        bo.append(b.max(1))
    return scatter(sm0, m), np.concatenate(sg), np.concatenate(bo)


def contrast_values(g, push, noise, size, low):
    """added later: slope of the group minus slope of the rest of the run, over its error; the floor of the noise holds for both"""
    ng = np.maximum(g[1], low * g[2][:, None])
    nr = np.maximum(noise - g[1], low * (size - g[2])[:, None])
    return np.abs(g[0] / ng - (push - g[0]) / nr) / np.sqrt(1 / ng + 1 / nr)


def audit_contrast(lk, st, reader, part, sm, A, w, of, many, dice):
    """the cuts of `audit` (same draws), every group compared with the rest: (loudest value, its token, right group)"""
    a = len(A)
    inA = np.zeros(lk.P)
    inA[A] = 1
    whole = sm[0].sum(0), sm[1].sum(0), float(lk.m.sum()), 0.02 * sm[2]
    for name, c in (
        ("match", lk.by(of, many)),
        ("half", lk.filled(A, 2, dice)),
        ("quarter", lk.filled(A, 4, dice)),
        ("two", lk.spread(A, 2, dice)),
        ("four", lk.spread(A, 4, dice)),
    ):
        if c is None:
            continue
        k = contrast_values(lk.groups(sm, *c), *whole)
        g, t = divmod(int(k.argmax()), k.shape[1])
        inter, size = np.add.reduceat(inA[c[0]], c[1][:-1]), np.diff(c[1])
        st.add(
            (reader, part, "contrast " + name), (k.max(), t, inter[g] > 0 if name in ("two", "four") else inter[g] >= 0.5 * min(a, size[g]))
        )


def contrast_untouched(lk, st, reader, part, sm0, a, dice, times=600):
    whole = sm0[0].sum(0), sm0[1].sum(0), float(lk.m.sum()), 0.02 * sm0[2]
    for name, r in (("match", 1), ("half", 2), ("quarter", 4)):
        for _ in range(times):
            c = (
                lk.filled(dice.choice(lk.P, a, replace=False), r, dice)
                if r > 1
                else (dice.permutation(lk.P).astype(np.int64), np.r_[0, np.cumsum(lk.even(lk.P, lk.P // a))].astype(np.int64))
            )
            if c is None:
                break
            st.add((1, reader, part, "contrast " + name), (contrast_values(lk.groups(sm0, *c), *whole).max(),))


def no_cut(sm0, times=2000, seed=941):
    """the untouched run without a cut: value of every token; loudest value of copies with random signs per prompt, and of prompts drawn again"""
    push, noise, _ = sm0
    P = len(push)
    z = push.sum(0) / np.sqrt(noise.sum(0))
    d = np.random.default_rng(seed)
    sg, bo = [], []
    for lo in range(0, times, 200):
        F = np.where(d.random((200, P)) < 0.5, -1, 1).astype(np.float32)
        sg.append(np.abs(F @ push / np.sqrt(noise.sum(0))).max(1))
        C = np.array([np.bincount(d.integers(P, size=P), minlength=P) for _ in range(200)], np.float32)
        bo.append(np.abs((C @ push) / np.sqrt(C @ noise)).max(1))
    return z, np.concatenate(sg), np.concatenate(bo)


if __name__ == "__main__":  # made-up numbers: my scan against audit_all of fast.c, for all kinds of cuts
    rng = np.random.default_rng(0)
    P, T = 200, 77
    m = rng.integers(3, 9, P)
    lots = rng.permutation(np.repeat(np.arange(P), m))
    n = len(lots)
    x01 = (rng.random((n, T)) < rng.uniform(0.2, 0.8, T)).astype(np.uint8)
    long = rng.lognormal(6, 1, n)
    true = rng.normal(size=n) * 0.3
    read = true + rng.normal(size=n) * 0.2 - 0.1 * x01[:, 5]
    au = Audit(x01, lots, long, 1.0)
    lk = Look(au)
    e, u = au.error(read, true)
    sm = lk.sums(e, u)
    worst = 0
    for t in range(40):
        many, of, en, q, w = au.cut([1, 3, 10, 50][t % 4], [1, t])
        A = np.unique(lots[q])
        c = [
            lk.by(of, many),
            lk.filled(A, 2, rng),
            lk.filled(A, 4, rng),
            lk.spread(A, 2, rng),
            lk.spread(A, 4, rng),
            (lk.nested(A, rng), lk.edge),
            (rng.permutation(P), lk.edge[::16]),
        ]
        for o_, g_ in [x for x in c if x is not None]:
            assert sorted(o_.tolist()) == list(range(P)) and g_[-1] == P and (np.diff(g_) > 0).all()
            lab = np.empty(P, int)
            lab[o_] = np.repeat(np.arange(len(g_) - 1), np.diff(g_))
            of2 = lab[lots]
            k = len(g_) - 1
            order = np.argsort(of2, kind="stable")
            size = np.bincount(of2, minlength=k).astype(np.int64)
            start = np.r_[0, np.cumsum(size)[:-1]].astype(np.int64)
            oe, ot, oc = fast.audit_all(
                au.x, order, au.band.astype(np.int8), start, size, [e], u[None], u[None] @ au.nb / au.nb.sum(), max(w, 0)
            )
            top, arg, atw, ss = lk.scan(lk.groups(sm, o_, g_), sm[2], max(w, 0))
            worst = max(worst, float(np.abs(top - oe[0]).max()), float(np.abs(np.abs(atw) - oc[0]).max()))
    g = lk.groups(sm, np.arange(P), lk.edge)
    j = lk.join(g, 16)
    g2 = lk.groups(sm, np.arange(P), lk.edge[::16])
    print(
        "largest difference to audit_all",
        worst,
        "| joined groups against groups summed at once",
        float(np.abs(j[0] - g2[0]).max()),
        float(np.abs(j[1] - g2[1]).max()),
        float(np.abs(j[2] - g2[2]).max()),
    )
    A = np.arange(9)
    o_, g_ = lk.filled(A, 4, rng)
    print("quarter: affected in the first group", np.isin(o_[: g_[1]], A).mean(), "groups", np.diff(g_))
    o_, g_ = lk.spread(A, 4, rng)
    print("four: affected per group", np.add.reduceat(np.isin(o_, A).astype(int), g_[:-1])[:6], "sizes", np.diff(g_)[:6])
    o_ = lk.nested(A, rng)
    print(
        "nested, 9 of 200: affected per group",
        {l: np.add.reduceat(np.isin(o_, A).astype(int), lk.edge[:: 96 // l][:-1]).max() for l in SEVERAL},
    )
