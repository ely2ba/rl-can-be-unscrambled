"""Judged-49B: the same with the response cut into pieces. A module."""

from parts import *


def metric_of(p, kind):
    """A = P^2 - 1 inside the 400 main directions [400, 400]. kind: a floor (number) or 'changes'"""
    if kind != "changes":
        return np.diag(shrink(p.size, float(kind)) - 1).astype(np.float32)
    inside = sum((p.qd[r].astype(np.float64) @ p.qd[r].T) for r in ROUNDS)
    every = sum(float(np.trace(p.dd[r].astype(np.float64))) for r in ROUNDS)
    outside = (every - np.trace(inside)) / (OUT - len(inside))  # power of one direction outside the main ones
    c = inside / outside
    return (np.linalg.inv(c + 0.01 * np.trace(c) / len(c) * np.eye(len(c))) - np.eye(len(c))).astype(np.float32)


def second_of(p, A):
    return lambda r: p.dd[r] + p.qd[r].T @ (A @ p.qd[r])


def features(p, kind, seed=0):
    """[words, d]: 1 ; (1, thinking) ; (1, thinking, 8 main directions of the written word, 8 of the word before)"""
    n = len(p.a.tokens)
    own = np.repeat(np.arange(len(p.a.length)), p.a.length)
    place = np.arange(n) - np.repeat(p.a.start[:-1], p.a.length)
    out = [np.ones(n, np.float32)]
    if kind >= 2:
        t = (place < p.a.border[own]).astype(np.float32)
        out.append((t - t.mean()) / t.std())
    if kind > 2:
        E = (np.asarray(p.rows.raw).astype(np.uint32) << 16).view(np.float32) * p.rows.norm - p.rows.mean
        c = np.sqrt(p.rows.count / p.rows.count.sum())[:, None]
        g = np.random.default_rng(seed).normal(size=(OUT, 24)).astype(np.float32)
        for _ in range(6):
            g = np.linalg.qr((E * c).T @ ((E * c) @ g))[0]
        u = np.linalg.svd((E * c) @ g, full_matrices=False)[2][:8].T
        f = E @ (g @ u)
        f = (f / np.sqrt((f**2 * c**2).sum(0))).astype(np.float32)
        del E
        now = f[p.rows.at]
        before = np.where(place[:, None] > 0, np.roll(now, 1, 0), 0)
        out += list(now.T) + list(before.T)
    return np.stack(out, 1)


def rich(p, kind, A, which, w, weight):
    """variant for `readings` with d features; only the drawn answers"""
    f = features(p, kind) * weight[:, None]
    d = f.shape[1]
    glob = np.concatenate([p.a.of[r][which[r]] for r in ROUNDS])
    F = p.rows.vectors(p.a, f, which=glob) / np.maximum(p.s, 1e-12)
    out, at = {}, 0
    for r in ROUNDS:
        n = len(which[r])
        x = F[at : at + n].reshape(n * d, OUT)
        at += n
        xq = x @ p.q
        D = change(p.run, r)
        out[r] = (
            (x @ x.T + xq @ A @ xq.T).reshape(n, d, n, d).astype(float),
            (x @ D + xq @ (A @ p.qd[r])).reshape(n, d, -1).astype(float),
            w[r],
            p.claimed[r][which[r]],
        )
    return out


def rich_many(p, kind, A, which, w, weights):
    """several variants at once, one pass over the changes. weights: {name: [words]}"""
    f = features(p, kind)
    d = f.shape[1]
    names = list(weights)
    glob = np.concatenate([p.a.of[r][which[r]] for r in ROUNDS])
    F = p.rows.vectors(p.a, np.concatenate([f * weights[n][:, None] for n in names], 1), which=glob) / np.maximum(p.s, 1e-12)
    out, at = {n: {} for n in names}, 0
    for r in ROUNDS:
        n = len(which[r])
        D = change(p.run, r)
        aq = A @ p.qd[r]
        for j, name in enumerate(names):
            x = F[at : at + n, j * d : (j + 1) * d].reshape(n * d, OUT)
            xq = x @ p.q
            out[name][r] = (
                (x @ x.T + xq @ A @ xq.T).reshape(n, d, n, d).astype(float),
                (x @ D + xq @ aq).reshape(n, d, -1).astype(float),
                w[r],
                p.claimed[r][which[r]],
            )
        at += n
    return out


def plain_variant(p, A, which, w, learn=None):
    out = {}
    for r in ROUNDS:
        i = p.a.of[r][which[r]]
        v, vq = p.v[i], p.vq[i]
        c = p.claimed[r][which[r]] * (1 if learn is None else learn[r])
        out[r] = (
            (v @ v.T + vq @ A @ vq.T)[:, None, :, None].astype(float),
            (p.fd[r][which[r]] + vq @ (A @ p.qd[r]))[:, None].astype(float),
            w[r],
            c,
        )
    return out


def adam_by_claim(p, floor_unused=None):
    """weight of every step of every round, with the size of the step's gradient guessed from the claimed advantages"""
    out = {}
    for r in ROUNDS:
        n = p.n[r]
        v = p.v[p.a.of[r]]
        size = []
        for st in draws(n, *SETUP[n]):
            c = np.bincount(st, minlength=n) * p.claimed[r]
            size.append(np.linalg.norm(c.astype(np.float32) @ v))
        size = np.maximum(np.array(size), 1e-3 * max(size))
        out[r] = adam_weights(size / np.sqrt((size**2).mean()))
    return out
