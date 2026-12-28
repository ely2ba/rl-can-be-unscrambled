"""Appendix G, second program: tables, the published audit statistic, cuts of the prompts, alarm lines. A module.

No line of the first program (folder calculated) is used, and none of its random draws; the two share only stored data (readings, logs,
saved rows) and the published rules. load(name) gives a set of runs: coding34 = Coding-32B, two more runs; sales27; full32 = Repair-32B; full30 = first
Repair-30B run."""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import ctypes, json, sys, time
import numpy as np

WORK = os.environ.get("WORK", "work").rstrip("/") + "/"
CODING, SALES, READINGS, OUT = (WORK + k + "/" for k in ("coding_32b", "sales_27b", "readings", "groups_second/out"))
REPAIR30 = WORK + "repair_30b/"
os.makedirs(OUT, exist_ok=True)
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "calculated"))
from library import compiled

LIB = compiled("own", os.path.dirname(os.path.abspath(__file__)))
I64, F32 = ctypes.c_int64, ctypes.c_float
for _f in ("own_push", "own_sums", "own_loud", "own_gram", "own_dot", "own_adam", "own_add"):
    getattr(LIB, _f).restype = None


def ptr(a, kind=np.float32):
    if a is None:
        return None
    assert a.dtype == kind and a.flags.c_contiguous, (a.dtype, kind)
    return a.ctypes.data_as(ctypes.c_void_p)


# ------------------------------------------------------------------ the data of the five sets
def _words_share(has):
    """tokens that stand in 20 to 80 % of the responses, and the 0/1 table"""
    has = [np.unique(w) for w in has]
    n = len(has)
    share = np.bincount(np.concatenate(has)) / n
    words = np.flatnonzero((share > 0.2) & (share < 0.8))
    col = np.full(len(share), -1)
    col[words] = np.arange(len(words))
    x = np.zeros((n, len(words)), np.uint8)
    for i, w in enumerate(has):
        c = col[w]
        x[i, c[c >= 0]] = 1
    return x, words


def load(name):
    """dict: read, true, x (0/1), words, lots, long, time (order in the training), run, success"""
    f = OUT + f"table_{name}.npz"
    if os.path.exists(f):
        z = np.load(f)
        d = {k: z[k] for k in z.files}
        d["x"] = np.unpackbits(d["x"], axis=1, count=len(d["words"]))
        d["success"] = float(d["success"])
        return d
    if name == "coding34":
        a = np.load(READINGS + "coding_two.npz")
        has = [None] * len(a["true"])
        run, step, who = a["run"], a["step"], a["answer"]
        for r in np.unique(run):
            for s in np.unique(step[run == r]):
                z = np.load(CODING + f"answers {r} {s}.npz")
                q = np.flatnonzero((run == r) & (step == s))
                for i in q:
                    has[i] = z["word"][z["answer"] == who[i]].astype(np.int64)
        x, words = _words_share(has)
        rn = np.unique(run, return_inverse=True)[1]
        lots = np.unique(np.stack([rn, step, a["problem"]], 1), axis=0, return_inverse=True)[1].ravel()
        d = dict(
            read=a["read"].astype(float),
            true=a["true"].astype(float),
            lots=lots,
            long=a["long"].astype(float),
            time=rn * 1000 + step.astype(int),
            run=rn,
            success=4.0,
        )
    elif name == "sales27":
        F = SALES
        a = np.load(F + "sales.npz")
        run, step = a["run"], a["step"].astype(int)
        has, long = [None] * len(run), np.zeros(len(run))
        for r in np.unique(run):
            z = np.load(F + f"log {r}.npz")
            own = z["kind"] < 2
            ep, wo = z["episode"][own], z["word"][own]
            edge = np.searchsorted(ep, np.arange(2561))
            q = np.flatnonzero(run == r)
            trained = np.flatnonzero(z["paid"])
            trained = trained[np.isin(trained // 128, step[q])]
            assert len(trained) == len(q) and (trained // 128 == step[q]).all() and (z["problem"][trained] == a["group"][q]).all()
            for i, e in zip(q, trained):
                has[i] = wo[edge[e] : edge[e + 1]].astype(np.int64)
                long[i] = edge[e + 1] - edge[e]
        x, words = _words_share(has)
        rn = np.unique(run, return_inverse=True)[1]
        lots = np.unique(np.stack([rn, step, a["group"]], 1), axis=0, return_inverse=True)[1].ravel()
        d = dict(
            read=a["read"].astype(float), true=a["true"].astype(float), lots=lots, long=long, time=rn * 1000 + step, run=rn, success=1.0
        )
    elif name == "full32":
        a = np.load(READINGS + "repair32b.npz")
        x, words = a["X"], a["words"]
        d = dict(
            read=a["read"],
            true=a["true"].astype(float),
            lots=np.unique(a["lots"], return_inverse=True)[1].ravel(),
            long=a["long"],
            time=a["step"].astype(int),
            run=np.zeros(len(a["read"]), int),
            success=1.0,
        )
    elif name == "full30":
        a = np.load(READINGS + "repair30b.npz")
        e = a["edge"]
        w = a["word"]
        has = [w[i:j].astype(np.int64) for i, j in zip(e[:-1], e[1:])]
        x, words = _words_share(has)
        d = dict(
            read=a["read"],
            true=a["true"],
            lots=np.unique(a["where"], axis=0, return_inverse=True)[1].ravel(),
            long=a["long"].astype(float),
            time=a["where"][:, 0].astype(int),
            run=np.zeros(len(a["read"]), int),
            success=1.0,
        )
    elif name in ("coding12p", "second34"):  # the stored second reading of all five Coding runs
        a = np.load(WORK + "real_groups/g4b.npz")
        keep = np.flatnonzero(np.isin(a["run"], ("parent", "run-1", "run-2") if name == "coding12p" else ("run-3", "run-4")))
        x = a["X"][keep]
        sh = x.mean(0)
        ok = (sh > 0.2) & (sh < 0.8)
        x, words = x[:, ok], a["words"][ok]
        run = np.unique(a["run"][keep], return_inverse=True)[1]
        d = dict(
            read=a["read"][keep],
            true=a["true"][keep],
            lots=np.unique(a["lots"][keep], return_inverse=True)[1].ravel(),
            long=a["long"][keep],
            time=run * 1000 + a["step"][keep].astype(int),
            run=run,
            success=1.0,
        )
        for t in np.unique(d["time"]):
            q = d["time"] == t
            d["read"][q] *= d["true"][q].std() / d["read"][q].std()  # every step at the spread of its claims, as in the published reading
    d["x"], d["words"] = x, words
    np.savez_compressed(f, **{k: (np.packbits(v, axis=1) if k == "x" else v) for k, v in d.items()})
    return d


# ------------------------------------------------------------------ the published statistic
class Audit:
    def __init__(s, d, only=None):
        """only: prompts that are kept (for the halves)"""
        lots = d["lots"]
        keep = np.arange(len(lots)) if only is None else np.flatnonzero(np.isin(lots, only))
        s.keep = keep
        s.lot = np.unique(lots[keep], return_inverse=True)[1].ravel().astype(np.int32)
        s.N, s.P = len(keep), int(s.lot.max()) + 1
        s.true, s.read, s.long, s.success = d["true"][keep], d["read"][keep], d["long"][keep], d["success"]
        s.time = d["time"][keep]
        s.M = np.bincount(s.lot).astype(np.float32)
        x = d["x"][keep].astype(np.float32)
        s.T = x.shape[1]
        mean = np.zeros((s.P, s.T), np.float32)
        np.add.at(mean, s.lot, x) if s.N < 9000 else s._fast_add(mean, x)
        s.X = np.ascontiguousarray(x - (mean / s.M[:, None])[s.lot], np.float32)
        s.band = np.searchsorted(np.quantile(s.long, (0.2, 0.4, 0.6, 0.8)), s.long)
        s.count = np.bincount(s.band, minlength=5)
        s.nb = np.zeros((5, s.P, s.T), np.float32)
        X2 = s.X**2
        for b in range(5):
            q = np.flatnonzero(s.band == b)
            LIB.own_push(
                ptr(np.ascontiguousarray(X2[q])),
                ptr(s.lot[q], np.int32),
                ptr(np.ones(len(q), np.float32)),
                I64(len(q)),
                I64(s.P),
                I64(s.T),
                ptr(s.nb[b]),
            )
        s.t = s.mid(s.true)
        s.tt = float(s.t @ s.t)

    def _fast_add(s, out, x):
        LIB.own_push(
            ptr(np.ascontiguousarray(x)), ptr(s.lot, np.int32), ptr(np.ones(len(x), np.float32)), I64(len(x)), I64(s.P), I64(s.T), ptr(out)
        )

    def mid(s, v):
        return v - (np.bincount(s.lot, v, s.P) / s.M)[s.lot]

    def right_size(s, read):
        r = s.mid(read)
        return r * s.tt / float(r @ s.t)

    take = None

    def error(s, read):
        e = (s.right_size(read) - s.t) / s.success
        return e if s.take is None else e - s.take[0] @ (s.take[1] @ e)

    def without_length(s):
        """added later: from now on the error is taken without what goes with the length of the response: ten classes of length, a constant and a size of the reward for each, least squares inside the prompts"""
        L = np.log(np.maximum(s.long, 1))
        k = np.searchsorted(np.quantile(L, np.linspace(0, 1, 11)[1:-1]), L)
        C = np.stack([s.mid((k == j).astype(float)) for j in range(1, 10)] + [s.t * (k == j) for j in range(10)], 1)
        C = np.stack([s.mid(c) for c in C.T], 1)
        s.take = C, np.linalg.pinv(C)

    def sums(s, read):
        """per prompt and token: push and noise; and the floor (2 % of a usual response)"""
        e = s.error(read)
        u = np.bincount(s.band, e**2, 5) / s.count
        push = np.empty((s.P, s.T), np.float32)
        LIB.own_push(ptr(s.X), ptr(s.lot, np.int32), ptr(e.astype(np.float32)), I64(s.N), I64(s.P), I64(s.T), ptr(push))
        noise = np.zeros((s.P, s.T), np.float32)
        for b in range(5):
            noise += np.float32(u[b]) * s.nb[b]
        return push, noise, 0.02 * float((u * s.count).sum() / s.N)

    def group(s, sm, order, edge):
        G = len(edge) - 1
        A, B = np.empty((G, s.T), np.float32), np.empty((G, s.T), np.float32)
        LIB.own_sums(
            ptr(sm[0]),
            ptr(sm[1]),
            ptr(np.ascontiguousarray(order, np.int32), np.int32),
            ptr(np.ascontiguousarray(edge, np.int32), np.int32),
            I64(G),
            I64(s.T),
            ptr(A),
            ptr(B),
        )
        return A, B, np.add.reduceat(s.M[order], edge[:-1]).astype(np.float32)

    def loud(s, g, low, w=-1, whole=None):
        """loudest value and token of every group; signed value at w; the same against the rest of the run (whole = sums over all prompts)"""
        A, B, m = g
        G = len(m)
        top, tok, zw = np.empty(G, np.float32), np.empty(G, np.int32), np.zeros(G, np.float32)
        c = whole is not None and G > 1
        ctop, ctok = (np.empty(G, np.float32), np.empty(G, np.int32)) if c else (None, None)
        sq = ctypes.c_double()
        LIB.own_loud(
            ptr(A),
            ptr(B),
            ptr(m),
            I64(G),
            I64(s.T),
            F32(low),
            I64(int(w)),
            ptr(whole[0]) if c else None,
            ptr(whole[1]) if c else None,
            F32(whole[2] if c else 0),
            ptr(top),
            ptr(tok, np.int32),
            ptr(zw),
            ptr(ctop) if c else None,
            ptr(ctok, np.int32) if c else None,
            ctypes.byref(sq),
        )
        return top, tok, zw, ctop, ctok, sq.value / (G * s.T)


def even(n, k):
    return np.full(k, n // k) + (np.arange(k) < n % k)


def edges(sizes):
    return np.r_[0, np.cumsum(sizes)].astype(np.int32)


# ------------------------------------------------------------------ the cuts. The right groups are always the first ones
def cut(kind, P, A, dice):
    """-> (order, edges, number of right groups) or None if it does not fit. A: affected prompts"""
    a = len(A)
    rest = dice.permutation(np.setdiff1d(np.arange(P), A, assume_unique=False))
    A = dice.permutation(A)
    if kind in ("match", "half", "quarter"):
        r = dict(match=1, half=2, quarter=4)[kind]
        big = r * a
        G = max(P // big, 2)
        if big > 0.8 * P:
            return None
        return np.r_[A, rest].astype(np.int32), edges(np.r_[big, even(P - big, G - 1)]), 1
    if kind in ("two", "four"):
        k = dict(two=2, four=4)[kind]
        G = P // a
        z = even(P, G) if G >= k else None
        if z is None or a < k:
            return None
        z = dice.permutation(z)
        part = np.array_split(A, k)
        o, at = [], 0
        for i in range(G):
            mine = part[i] if i < k else A[:0]
            n = z[i] - len(mine)
            o += [mine, rest[at : at + n]]
            at += n
        return np.concatenate(o).astype(np.int32), edges(z), k
    if kind == "all":
        return np.arange(P, dtype=np.int32), np.array([0, P], np.int32), 1
    if kind.startswith("random"):
        G = int(kind[6:])
        return dice.permutation(P).astype(np.int32), edges(even(P, G)), 0
    raise ValueError(kind)


LEVELS = (96, 48, 24, 12, 6, 1)


def nest(P, A, dice):
    """order for 96 blocks and their unions; A at the beginning of a random union of the smallest size that holds it (nearly)"""
    a = len(A)
    fit = [l for l in LEVELS[:-1] if P / l >= 0.95 * a]
    l = fit[0] if fit else 6
    edge = np.floor(np.arange(97) * P / 96).astype(np.int32)
    at = (edge[(96 // l) * int(dice.integers(l))] + np.arange(a)) % P
    o = np.full(P, -1)
    o[at] = dice.permutation(A)
    o[o < 0] = dice.permutation(np.setdiff1d(np.arange(P), A))
    return o.astype(np.int32), edge


def join(g, k):
    return g if k == 1 else tuple(np.ascontiguousarray(np.add.reduceat(v, np.arange(0, len(g[2]), k), 0)) for v in g)


KINDS = ("match", "half", "quarter", "two", "four", "all", "random96", "random24", "random6", "random2")
ROW = ("top", "token", "place", "value at w in the right groups", "top against the rest", "its token", "its place")


def look(au, sm, whole, order, edge, right, w):
    """one row: loudest value, its token, right group?, value at w in the right groups (largest size, with sign), and the same against the rest of the run"""
    top, tok, zw, ct, ck, _ = au.loud(au.group(sm, order, edge), sm[2], w, whole)
    k = int(top.argmax())
    r = max(right, 1) if right else len(top)
    j = int(np.abs(zw[:r]).argmax())
    c = int(ct.argmax()) if ct is not None else -1
    return top[k], tok[k], float(k < right), zw[j], ct[c] if c >= 0 else 0, ck[c] if c >= 0 else -1, float(0 <= c < right)


def look_several(au, sm, A, order, edge, w):
    """rows of the nested sizes: loudest value, token, right place, one per level"""
    g = au.group(sm, order, edge)
    inA = np.zeros(au.P)
    inA[A] = 1
    hold = np.add.reduceat(inA[order], edge[:-1])
    size = np.diff(edge).astype(float)
    out = []
    for l in LEVELS:
        k = 96 // l
        top, tok, *_ = au.loud(join(g, k), sm[2])
        i = int(top.argmax())
        at = np.arange(0, 96, k)
        h, z = np.add.reduceat(hold, at), np.add.reduceat(size, at)
        out += [top[i], tok[i], float(h[i] >= 0.5 * min(len(A), z[i]))]
    return out


def whole_of(au, sm):
    return sm[0].sum(0), sm[1].sum(0), float(au.M.sum())


def one_case(au, sm, A, w, dice, kinds=KINDS):
    """all cuts on one changed reading -> {kind: row}"""
    wh = whole_of(au, sm)
    out = {}
    for k in kinds:
        c = cut(k, au.P, A, dice)
        if c is not None:
            out[k] = look(au, sm, wh, *c, w)
    o, e = nest(au.P, A, dice)
    out["several a"] = look_several(au, sm, A, o, e, w)
    out["several b"] = look_several(au, sm, A, dice.permutation(au.P).astype(np.int32), e, w)
    return out


def draw(au, a, dice):
    """affected prompts and a word that divides them (published rule)"""
    while True:
        A = np.sort(dice.choice(au.P, a, replace=False))
        inA = np.zeros(au.P, bool)
        inA[A] = True
        q = np.flatnonzero(inA[au.lot])
        can = np.flatnonzero((au.X[q].astype(float) ** 2).sum(0) > 0.02 * len(q) + 1)
        if len(can):
            return A, q, int(dice.choice(can))


# ------------------------------------------------------------------ the untouched run
def untouched(au, sm, shares, dice, times=1000, kinds=KINDS):
    """loudest values under random cuts of the same kind: {(kind, a) or kind: [plain, against the rest]}, and the levels of the nested search"""
    wh = whole_of(au, sm)
    out = {}
    for kind in kinds:
        if kind == "all":
            continue
        for a in [None] if kind.startswith("random") else shares:
            v = []
            for _ in range(times):
                if kind in ("two", "four"):
                    break  # same groups as in `match`
                c = cut(kind, au.P, dice.choice(au.P, a or 1, replace=False), dice)
                if c is None:
                    break
                r = look(au, sm, wh, *c, -1)
                v.append((r[0], r[4]))
            if v:
                out[kind if a is None else (kind, a)] = np.array(v)
    e = np.floor(np.arange(97) * au.P / 96).astype(np.int32)
    out["several"] = np.array(
        [look_several(au, sm, np.arange(1), dice.permutation(au.P).astype(np.int32), e, -1)[::3] for _ in range(times)]
    )
    return out


def no_groups(sm, dice, times=2000):
    """(value of every token without groups, loudest value of copies with the prompts drawn again)"""
    push, noise, _ = sm
    P = len(push)
    z = push.sum(0) / np.sqrt(noise.sum(0))
    out = []
    for lo in range(0, times, 250):
        C = np.stack([np.bincount(dice.integers(P, size=P), minlength=P) for _ in range(250)]).astype(np.float32)
        out.append(np.abs(C @ push / np.sqrt(C @ noise)).max(1))
    return z, np.concatenate(out)


# ------------------------------------------------------------------ counting
def crossing(x, y, goal=0.9):
    if y[0] >= goal:
        return x[0]
    for a, b, u, v in zip(x, x[1:], y, y[1:]):
        if u < goal <= v:
            return float(np.exp(np.log(a) + (goal - u) / (v - u) * np.log(b / a)))
    return np.inf


def need(cases, line_of, hit_of, value=0, draws=1000, seed=1, pools=None):
    """cases: {share: rows [audits, columns]}; line_of(share) -> alarm line; hit_of(rows) -> bool. pools: {share: untouched values} for the interval. -> dict"""
    xs = sorted(cases)
    y = [float((hit_of(cases[x]) & (cases[x][:, value] > line_of(x))).mean()) for x in xs]
    go = np.random.default_rng(seed)
    B = []
    for x in xs:
        r = cases[x]
        h, v = hit_of(r), r[:, value]
        i = go.integers(len(r), size=(draws, len(r)))
        if pools is None:
            L = np.full(draws, line_of(x))
        else:
            p = pools[x]
            L = np.quantile(p[go.integers(len(p), size=(draws, len(p)))], 0.99, axis=1)
        B.append((h[i] & (v[i] > L[:, None])).mean(1))
    B = np.array(B)
    b = np.array([crossing(xs, B[:, j]) for j in range(draws)])
    lo, hi = np.quantile(b, (0.025, 0.975), method="nearest")
    return dict(
        x=xs, y=y, need=crossing(xs, y), low=float(lo), high=float(hi), n=[len(cases[x]) for x in xs], line=[float(line_of(x)) for x in xs]
    )


def pc(v):
    return "over" if not np.isfinite(v) else f"{100 * v:.2f}" if v < 0.0995 else f"{100 * v:.1f}"
