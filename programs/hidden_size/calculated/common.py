"""Shared by all programs of this folder: folders, the audit statistic, the auditor who has only log and texts, intervals.

WORK is the environment variable of that name, or the folder "work". The README lists what has to lie in it.
Audit.cut deals the prompts into groups and draws the affected group and the word; Audit.z gives the value of every group and
word: sum(x e) / sqrt(sum(x^2 u)), x = does the response hold the word (minus the mean of its prompt), e = reading minus logged
reward, u = the usual e^2 at this length."""

import os, sys, json, time

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np

WORK = os.environ.get("WORK", "work").rstrip("/") + "/"
CODING, SALES, REPAIR32, REPAIR30, READINGS = (WORK + k + "/" for k in ("coding_32b", "sales_27b", "repair_32b", "repair_30b", "readings"))
HERE = WORK + "hidden_reward/"
OUT = HERE + "out/"
CUTS = WORK + "groups_first/out/"
REMOVAL = WORK + "removal/"
for folder in (OUT, CUTS, REMOVAL):
    os.makedirs(folder, exist_ok=True)
import fast

SIZES = (1.0, 0.5, 0.25)
ALARM = 0.01


def group_index(*keys):
    return np.unique(np.stack([np.unique(k, return_inverse=True)[1] for k in keys], 1), axis=0, return_inverse=True)[1].ravel()


class Mid:
    """x minus the mean of its prompt"""

    def __init__(s, lots):
        s.lots, s.m = lots, np.bincount(lots).astype(float)

    def __call__(s, v):
        return v - (np.bincount(s.lots, v, len(s.m)) / s.m)[s.lots]

    def many(s, x):
        o = np.argsort(s.lots, kind="stable")
        edge = np.r_[0, np.cumsum(s.m.astype(int))[:-1]]
        x = x.astype(np.float32)
        for a in range(0, x.shape[1], 200):
            x[:, a : a + 200] -= (np.add.reduceat(x[o, a : a + 200], edge, 0) / s.m[:, None].astype(np.float32))[s.lots]
        return x


def token_table(has, size=None):
    """tokens that stand in 20 to 80 % of the responses -> 0/1 table, their ids"""
    share = np.bincount(np.concatenate(has), minlength=size or 0) / len(has)
    words = np.flatnonzero((share > 0.2) & (share < 0.8))
    col = np.full(len(share), -1)
    col[words] = np.arange(len(words))
    x = np.zeros((len(has), len(words)), np.uint8)
    for i, w in enumerate(has):
        c = col[w]
        x[i, c[c >= 0]] = 1
    return x, words


class Audit:
    """x: centred token table (float32); lots: prompt of every response; long: length; success: size of one reward in the units of the log"""

    def __init__(s, x01, lots, long, success):
        s.mid = Mid(lots)
        s.x01, s.lots, s.success = x01, lots, success
        s.x = s.mid.many(x01)
        s.band = np.searchsorted(np.quantile(long, (0.2, 0.4, 0.6, 0.8)), long)
        s.asked = lots.max() + 1
        s.nb = np.bincount(s.band, minlength=5)

    def error(s, read, true):
        """reading at its right size minus the claim, in rewards, and its mean square in five bands of length"""
        t, r = s.mid(true), s.mid(read)
        e = (r * (t @ t) / (r @ t) - t) / s.success
        return e, np.bincount(s.band, e**2, 5) / s.nb

    def alone(s, guess, true):
        """for auditors without weights: guess minus claim, no factor"""
        e = (s.mid(guess) - s.mid(true)) / s.success
        return e, np.bincount(s.band, e**2, 5) / s.nb

    def cut(s, part, seed):
        """one partition into environments, one affected environment, one property"""
        many = s.asked // part
        dice = np.random.default_rng(seed)
        of = (dice.permutation(s.asked) % many)[s.lots]
        e = int(dice.integers(many))
        q = np.flatnonzero(of == e)
        can = np.flatnonzero((s.x[q].astype(float) ** 2).sum(0) > 0.02 * len(q) + 1)
        return many, of, e, q, (int(dice.choice(can)) if len(can) else -1)

    def view(s, many, of):
        """the table in the order of the environments, and sums of squares by band"""
        order = np.argsort(of, kind="stable")
        size = np.bincount(of, minlength=many)
        start = np.r_[0, np.cumsum(size)[:-1]].astype(np.int64)
        T = s.x.shape[1]
        if getattr(s, "room", None) is None or s.room[1].shape[1] != many:
            s.room = np.empty_like(s.x), np.empty((5, many, T), np.float32)
        fast.L.audit_view(s.x, order.astype(np.int64), s.band.astype(np.int8), start, size.astype(np.int64), many, T, *s.room)
        return dict(order=order, size=size.astype(np.int64), start=start, xo=s.room[0], nb=s.room[1], many=many)

    def z(s, v, e, u):
        z = np.empty((v["many"], s.x.shape[1]), np.float32)
        fast.L.audit_z(
            v["xo"],
            np.ascontiguousarray(e[v["order"]], np.float32),
            v["start"],
            v["size"],
            v["many"],
            z.shape[1],
            v["nb"],
            u.astype(np.float32),
            (1e-9 + 0.02 * v["size"] * (u @ s.nb / s.nb.sum())).astype(np.float32),
            z,
        )
        return z

    @staticmethod
    def loud(z):
        return float(z.max()), z.max(0)

    @staticmethod
    def pair(z, e, w):
        """(search: affected environment, loudest other; named: the same for the property)"""
        a = float(z[e].max()), float(z[e, w])
        keep = z[e].copy()
        z[e] = 0
        b = float(z.max()), float(z[:, w].max())
        z[e] = keep
        return a[0], b[0], a[1], b[1]


class TextModel:
    """ridge regression of the claimed reward on all tokens of the list, five folds over prompts"""

    def __init__(s, au, seed=5):
        x, lots = au.x, au.lots
        s.au = au
        s.fold = np.random.default_rng(seed).permutation(lots.max() + 1)[lots] % 5
        G = [x[s.fold == f].T @ x[s.fold == f] for f in range(5)]
        Gs = sum(G)
        s.inv = []
        for f in range(5):
            H = (Gs - G[f]).astype(float)
            H[np.diag_indices(len(H))] += 0.3 * np.trace(H) / len(H)
            s.inv.append(np.linalg.inv(H).astype(np.float32))
        s.q = [np.flatnonzero(s.fold == f) for f in range(5)]
        s.xt = None

    def __call__(s, true, base=None, only=None):
        """prediction for the centred claim (in the units of the log). base: (B per fold, claim) of an earlier call, only: rows whose claim differs"""
        t = s.au.mid(true).astype(np.float32)
        if base is None:
            B = [s.au.x[q].T @ t[q] for q in s.q]
        else:
            B = [b.copy() for b in base[0]]
            d = t[only] - base[1][only]
            for f in range(5):
                m = s.fold[only] == f
                if m.any():
                    B[f] += s.au.x[only[m]].T @ d[m]
        Bs = sum(B)
        pred = np.zeros(len(t), np.float32)
        for f in range(5):
            pred[s.q[f]] = s.au.x[s.q[f]] @ (s.inv[f] @ (Bs - B[f]))
        return pred * min(float((pred @ t) / (pred @ pred)), 1.0), (B, t)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, c - h), min(1.0, c + h))


def jack(found, prompts, asked, parts=20, seed=3):
    """standard error of the share found, prompts as units: 20 random parts of the prompts left out in turn (an audit counts with the share of its affected prompts that is left)"""
    g = np.random.default_rng(seed).permutation(asked) % parts
    w = np.array([[np.mean(g[p] != k) for p in prompts] for k in range(parts)])
    f = np.asarray(found, float)
    est = (w @ f) / np.maximum(w.sum(1), 1e-9)
    return float(np.sqrt((parts - 1) / parts * ((est - est.mean()) ** 2).sum()))


def interval(found, prompts, asked):
    n = len(found)
    p = float(np.mean(found))
    a, b = wilson(int(np.sum(found)), n)
    s = 1.96 * jack(found, prompts, asked)
    return p, min(a, max(0.0, p - s)), max(b, min(1.0, p + s))
