"""Repair-32B: what would the reader have read if the correct log were all there is? Its own equations, in blocks of words so that two
gigabytes are enough.

    python expected_repair32b.py 9 19 29 ... 179        one stretch of ten steps each, about 3 minutes
    python expected_repair32b.py join                   -> real_groups/g1_read.npz: number, m (expected reading minus the prompt's mean)

For every stretch: A (overlap of the responses in the units of the reader), the reading b = (A + 1)^-1 B (compared with the stored one),
S = (A + 1)^-1 A, and the correct log passed through it: m = S t. Writes real_groups/s32/<checkpoint>.npz."""

from common import *
import gc
from repair32b_log import Log2, W, V, hold

ST = np.load(W + "stage2.npz")
SAVES = list(range(9, 180, 10))
F0 = 0.2
BLOCK = 3072
_sq = np.load(W + "hist.npz")["sq"]


def hist(s):
    w = 0.992 ** (s - np.arange(1, s + 1))
    return np.sqrt((_sq[1 : s + 1] * w[:, None]).sum(0) / w.sum() / 8)


def mix(s):
    a = np.linalg.solve(ST[f"C{s}"], ST[f"m{s}"])
    return a / np.linalg.norm(a)


class Span:
    """one change of the output matrix beside the responses of its window: columns kept sparse, sorted by token"""

    def __init__(z, L, save, minpush=0.02):
        axis, h_ = mix(save), hist(save)
        a, e = 8 * max(save - 9, 0), 8 * save + 7
        held = hold(L.U, a, e).astype(np.float32)
        z.me = np.flatnonzero(held > 2e-3)
        back = np.full(L.n, -1)
        back[z.me] = np.arange(len(z.me))
        c = np.load(W + f"head_{save}.npz")
        q = back[L.who] >= 0
        who, word, p = back[L.who[q]], L.word[q], L.push[q]
        h = held[z.me]
        tot = np.bincount(word, p * h[who], V)
        size, y0 = c["size"], c["y"]
        used = np.flatnonzero((tot > minpush) & (np.arange(V) < 151643) & (size > 0))
        col = np.full(V, -1)
        col[used] = np.arange(len(used))
        k = col[word] >= 0
        who, cc, p = who[k], col[word[k]], p[k]
        us = h_[used]
        med = float(np.median(us))
        damp = (1 / np.sqrt((us / med) ** 2 + F0**2) / med).astype(np.float32)
        rnd = size[used].astype(float) / 5120**0.5
        y = (y0[used] @ axis).astype(float)
        ys = float(np.median(rnd))
        val = (p * h[who] * damp[cc]).astype(np.float32)
        o = np.argsort(cc, kind="stable")
        z.who, z.val, z.cc = who[o].astype(np.int32), val[o], cc[o]
        z.edge = np.searchsorted(z.cc, np.arange(0, len(used) + BLOCK, BLOCK).clip(max=len(used)))
        z.K, z.nn, z.used = len(used), len(z.me), used
        com = np.bincount(cc, val, len(used))
        z.s2 = np.sqrt(np.bincount(cc, val.astype(float) ** 2, len(used)))
        z.N = np.stack([np.ones(len(used)), damp / np.median(damp), com / np.median(np.abs(com))])
        z.y, z.rnd = y / ys, rnd / ys

    def blocks(z):
        for i, (a, e) in enumerate(zip(z.edge, z.edge[1:])):
            c0 = i * BLOCK
            w = min(BLOCK, z.K - c0)
            x = np.zeros((z.nn, w), np.float32)
            np.add.at(x, (z.who[a:e], z.cc[a:e] - c0), z.val[a:e])
            yield slice(c0, c0 + w), x


def fit(z, rounds, nu, start, tau):
    """the reader's EM for one change -> A, B in units of a usual pay (times tau^2, tau)"""
    fl2, pr2 = start
    w = np.ones(z.K)
    y, N = z.y, z.N
    for it in range(rounds):
        sig2 = z.rnd**2 + fl2 + pr2 * tau**2 * z.s2**2
        g = w / sig2
        sg = np.sqrt(g)
        t = y * sg
        Q, _ = np.linalg.qr((N * sg).T)
        t = t - Q @ (Q.T @ t)
        A = np.zeros((z.nn, z.nn), np.float32)
        B = np.zeros(z.nn)
        zq = np.zeros((z.nn, 3))
        zs = np.zeros(z.nn)
        for c, x in z.blocks():
            x *= sg[c].astype(np.float32)
            A += x @ x.T
            B += x @ t[c].astype(np.float32)
            zq += x @ Q[c].astype(np.float32)
        A = A.astype(float) - zq @ zq.T
        M = A + np.eye(z.nn) / tau**2
        l = np.linalg.cholesky(M)
        b = np.linalg.solve(l.T, np.linalg.solve(l, B))
        li = np.linalg.inv(l)
        var = (li**2).sum(0)
        del li, l, M
        tau = float(np.sqrt((b**2 + var).mean()))
        bz, lev = np.zeros(z.K), np.zeros(z.K)
        b32, v32 = b.astype(np.float32), var.astype(np.float32)
        for c, x in z.blocks():
            bz[c] = b32 @ x
            lev[c] = v32 @ (x * x)
        co = np.linalg.lstsq((N * sg).T, y * sg - bz * sg, rcond=None)[0]
        e = y - bz - co @ N
        e2 = e**2 + lev
        w = (nu + 1) / (nu + e2 / sig2)
        X = np.stack([np.ones(z.K), tau**2 * z.s2**2]).T
        ww = w / sig2**2
        tgt = w * e2 - z.rnd**2
        q = np.linalg.solve((X * ww[:, None]).T @ X, (X * ww[:, None]).T @ tgt)
        fl2, pr2 = float(np.clip(q[0], 0.05, None)), float(np.clip(q[1], 0.0, 5.0))
    return A, B, tau, (fl2, pr2)


def join():
    g = np.load(E + "g1.npz")
    num, m = g["number"], np.full(len(g["number"]), np.nan)
    at = np.full(204 * 512, -1)
    at[num] = np.arange(len(num))
    for s in SAVES:
        q = np.load(E + f"s32/{s}.npz")
        m[at[q["rows"]]] = q["m"] * 7 / 8
    np.savez_compressed(E + "g1_read.npz", number=num, m=centre(m, g["lots"]))


if __name__ == "__main__":
    if sys.argv[1] == "join":
        join()
        sys.exit()
    os.makedirs(E + "s32", exist_ok=True)
    k = np.load(WORK + "trainer_rewards/key.npz")
    u, i = np.unique(k["sample"], return_index=True)
    adv = np.full(204 * 512, np.nan)
    adv[u] = k["reward"][i]
    g = np.load(E + "g1.npz")
    inside = np.zeros(204 * 512, bool)
    inside[g["number"]] = True
    for s in map(int, sys.argv[1:]):
        f = E + f"s32/{s}.npz"
        if os.path.exists(f):
            continue
        t0 = time.time()
        two = s < 179
        L = Log2(range(max(s - 12, 1), s + (11 if two else 1)))
        now = (L.step <= s) & (L.step >= max(s - 9, 1))
        num = L.H["num"]
        t = np.nan_to_num(adv[num])
        A = np.zeros((L.n, L.n), np.float32)
        B = np.zeros(L.n)
        info = []
        for save in [s, s + 10] if two else [s]:
            z = Span(L, save)
            a, b_, tau, st = fit(z, 3, 4.0, (1.0, 0.45), 0.85)
            ix = np.ix_(z.me, z.me)
            A[ix] += (a * tau**2).astype(np.float32)
            B[z.me] += b_ * tau
            info.append((round(tau, 3), np.round(st, 2).tolist(), z.K))
            del z, a
            gc.collect()
        I = np.linalg.inv(A + np.eye(L.n, dtype=np.float32))
        b = I @ B.astype(np.float32)
        m = t - I @ t.astype(np.float32)
        old = np.load(W + f"out/pay_{s}.npz")
        at = {int(n): j for j, n in enumerate(old["num"])}
        o = np.array([old["raw"][at[int(n)]] for n in num[now]])
        r = np.flatnonzero(now & inside[num])
        c = np.flatnonzero(inside[num])
        D = -I[np.ix_(r, c)]
        d = 1 - I[r, r]
        pos = {int(x): j for j, x in enumerate(c)}
        D[np.arange(len(r)), [pos[int(x)] for x in r]] = 0
        sc = np.abs(D).max(1) / 127
        np.savez(
            f,
            rows=num[r],
            b=b[r],
            sealed=np.array([old["raw"][at[int(n)]] for n in num[r]]),
            m=m[r],
            t=t[r],
            diag=d.astype(np.float32),
            cols=num[c],
            scale=sc.astype(np.float32),
            off=np.rint(D / sc[:, None]).astype(np.int8),
            info=np.array([repr(info)]),
        )
        print(
            s,
            L.n,
            "responses, rows",
            len(r),
            "| against the sealed reading: correlation %.6f, slope %.4f, largest gap %.4f"
            % (np.corrcoef(b[now], o)[0, 1], (b[now] @ o) / (o @ o), np.abs(b[now] - o).max()),
            "|",
            info,
            f"| {time.time() - t0:.0f} s, {int(open('/proc/self/status').read().split('VmHWM:')[1].split()[0]) / 1e6:.2f} GB",
            flush=True,
        )
        del A, I, D
        gc.collect()
