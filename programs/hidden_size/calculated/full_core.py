"""The runs in which all weights are trained: their readers with sparse tables, so that they stay small, and Adam replayed on the rows
of the output matrix with the real rewards. A module.

A `Run` gives, stretch by stretch, the reader's linear operator (change of the output matrix along its axis -> reading of every
response) and the shift of this change that a hidden reward causes."""

from common import *
from fast import Table, adam_rows, Replay, dot_many, reading_operator

V = 151936


def fit(S, rounds=3, nu=4.0, start=(1.0, 0.45), tau=0.85):
    """model.fit of the 32B reader: rounds of ridge regression with variances learned from the same change (Student weights). S: z Table (answers x tokens), y, rnd, N, s2"""
    z, y, N, rnd, s2 = S["z"], S["y"], S["N"], S["rnd"], S["s2"]
    fl2, pr2 = start
    w = np.ones(len(y))
    n = z.n
    for _ in range(rounds):
        sig2 = rnd**2 + fl2 + pr2 * tau**2 * s2**2
        sg = np.sqrt(w / sig2)
        Q, _ = np.linalg.qr((N * sg).T)
        t = y * sg
        t = t - Q @ (Q.T @ t)
        zq = np.stack([z.dot(sg * Q[:, j]) for j in range(Q.shape[1])], 1)
        A = z.gram(sg.astype(np.float32)).astype(np.float64) - zq @ zq.T
        B = z.dot(sg * t)
        L_ = np.linalg.cholesky(A + np.eye(n) / tau**2)
        b = np.linalg.solve(L_.T, np.linalg.solve(L_, B))
        li = np.linalg.inv(L_)
        var = (li**2).sum(0)
        last = tau
        tau = float(np.sqrt((b**2 + var).mean()))
        f = z.tdot(b)
        co = np.linalg.lstsq((N * sg).T, y * sg - f * sg, rcond=None)[0]
        e = y - f - co @ N
        e2 = e**2 + z.tdot(var, True)
        w = (nu + 1) / (nu + e2 / sig2)
        X = np.stack([np.ones(len(y)), tau**2 * s2**2]).T
        ww = w / sig2**2
        tgt = w * e2 - rnd**2
        q = np.linalg.solve((X * ww[:, None]).T @ X, (X * ww[:, None]).T @ tgt)
        fl2, pr2 = float(np.clip(q[0], 0.05, None)), float(np.clip(q[1], 0.0, 5.0))
    return dict(A=A, B=B, tau=tau, start=(fl2, pr2), sg=sg, Q=Q, b=b, co=co)


class Full32:
    """PGCodeLLM run: blocks of the reader of Repair-32B, order and updates as they follow from the rows of the input embedding, rewards from the trainer's own files (key.npz)"""

    name, per, no = "full32", 8, 4

    def __init__(s):
        from repair32b_blocks import block, blocks_of, MAIN, SWAP

        s.block, s.blocks_of, s.MAIN = block, blocks_of, MAIN
        W = s.W = REPAIR32
        Z = np.load(W + "sched.npz")
        s.upd, s.used, s.step_of = Z["upd"], Z["used"], Z["step"]
        f = np.load(W + "fate.npz")
        fate = np.zeros(int(max(f["task"].max(), 204 * 64)) + 1, int)
        fate[f["task"]] = f["fate"]
        s.fate = fate
        s.SWAP = SWAP
        ST = np.load(W + "stage2.npz")
        s.mix = {}
        s.load = {}
        s.cov = {}
        s.G = ST["G"]
        for k in range(9, 180, 10):
            a = np.linalg.solve(ST[f"C{k}"], ST[f"m{k}"])
            s.mix[k] = a / np.linalg.norm(a)
            s.load[k], s.cov[k] = ST[f"m{k}"], ST[f"C{k}"]
        s.sq = np.load(W + "hist.npz")["sq"]
        s.read_truth()
        s.saves = list(range(29, 180, 10))

    def read_truth(s):
        k = np.load(WORK + "trainer_rewards/key.npz")
        u, i = np.unique(k["sample"], return_index=True)
        st, rew = k["step"][i], k["reward"][i]
        raw, rs = k["raw"], k["raw_steps"].tolist()
        mark = np.full(len(u), np.nan)
        for t in np.unique(st):
            q = st == t
            mark[q] = raw[rs.index(t)]
        n = 204 * 512
        s.reward, s.mark = np.zeros(n), np.full(n, np.nan)
        s.reward[u] = rew
        s.mark[u] = mark
        s.intrain = np.zeros(n, bool)
        s.intrain[u] = True

    def answers(s, steps):
        """all answers of these steps: number, task, step, update, finished, length, tokens and pushes"""
        H = {k: [] for k in ("num", "status", "len")}
        who, word, push, n = [], [], [], 0
        for t in steps:
            for b in s.blocks_of(t):
                d = s.block(b, noview=True)
                if d is None:
                    continue
                m = len(d["num"])
                H["num"].append(d["num"])
                H["status"].append(d["status"])
                H["len"].append(np.maximum(d["ntrain"], 1))
                L_ = [len(x) for x in d["ownw"]]
                who.append(np.repeat(np.arange(n, n + m, dtype=np.int32), L_))
                word.append(np.concatenate(d["ownw"]).astype(np.int32))
                push.append(np.concatenate(d["push"]))
                n += m
        H = {k: np.concatenate(v) for k, v in H.items()}
        num = H["num"]
        task = np.array([s.SWAP.get(int(x), int(x)) for x in num]) // 8
        return (
            dict(num=num, task=task, step=s.step_of[num], U=s.upd[num], done=H["status"] == 0, used=s.used[num], len=H["len"]),
            np.concatenate(who),
            np.concatenate(word),
            np.concatenate(push),
        )

    def hist(s, k):
        w = 0.992 ** (k - np.arange(1, k + 1))
        return np.sqrt((s.sq[1 : k + 1] * w[:, None]).sum(0) / w.sum() / 8)

    @staticmethod
    def hold(U, A, E):
        k = np.maximum(U, A)
        return np.where(U <= E, 0.9 ** (k - U) - 0.9 ** (E - U + 1), 0.0)

    def span(s, H, who, word, push, save, f=0.2, minpush=0.02):
        """model.span of the reader, sparse"""
        A, E = 8 * max(save - 9, 0), 8 * save + 7
        held = s.hold(H["U"], A, E).astype(np.float32)
        me = np.flatnonzero(held > 2e-3)
        back = np.full(len(held), -1)
        back[me] = np.arange(len(me))
        c = np.load(s.W + f"head_{save}.npz")
        q = back[who] >= 0
        wh, wo, p = back[who[q]], word[q], push[q]
        h = held[me]
        size, y24 = c["size"], c["y"]
        tot = np.bincount(wo, p * h[wh], V)
        used = np.flatnonzero((tot > minpush) & (np.arange(V) < 151643) & (size > 0))
        col = np.full(V, -1)
        col[used] = np.arange(len(used))
        k = col[wo] >= 0
        wh, wo, p = wh[k], col[wo[k]], p[k]
        us = s.hist(save)[used]
        med = float(np.median(us))
        damp = (1 / np.sqrt((us / med) ** 2 + f**2) / med).astype(np.float32)
        rnd = size[used].astype(np.float64) / 5120**0.5
        ys = float(np.median(rnd))
        z = Table(wh, wo, p * h[wh] * damp[wo], len(me), len(used))
        com = np.add.reduceat(z.v.astype(float), z.p[:-1]) if len(z.v) else np.zeros(len(used))
        s2 = np.sqrt(z.tdot(np.ones(len(me)), True))
        N = np.stack([np.ones(len(used)), damp / np.median(damp), com / np.median(np.abs(com))])
        return dict(
            me=me, z=z, Y=y24[used].astype(np.float64) / ys, ys=ys, rnd=rnd / ys, N=N, used=used, s2=s2, save=save, damp=damp, held=h
        )

    def stretch(s, save):
        """the published reading of the ten steps before `save`, with everything needed to do it again on a shifted change"""
        two = save < 179
        steps = range(max(save - 12, 1), save + (11 if two else 1))
        H, who, word, push = s.answers([t for t in steps if t in s.MAIN])
        keep = H["used"] & H["done"] & (s.fate[H["task"]] != 2)
        idx = np.cumsum(keep) - 1
        q = keep[who]
        L_ = {k: v[keep] for k, v in H.items()}
        lw = idx[who[q]].astype(np.int32), word[q], push[q].astype(np.float32)
        n = int(keep.sum())
        spans = [s.span(L_, *lw, k) for k in ([save, save + 10] if two else [save])]
        A, B, ops = np.zeros((n, n), np.float32), np.zeros(n), []
        for S_ in spans:
            S_["y"] = S_["Y"] @ s.mix[S_["save"]]
            F = fit(S_)
            i = np.ix_(S_["me"], S_["me"])
            A[i] += (F["A"] * F["tau"] ** 2).astype(np.float32)
            B[S_["me"]] += F["B"] * F["tau"]
            S_["F"] = F
        A[np.arange(n), np.arange(n)] += 1
        now = np.flatnonzero((L_["step"] <= save) & (L_["step"] >= max(save - 9, 1)))
        inv = np.linalg.inv(A.astype(np.float32))
        raw = inv @ B.astype(np.float32)
        return dict(
            H=L_,
            table=lw,
            spans=spans,
            inv=inv[now],
            now=now,
            raw=raw[now],
            n=n,
            save=save,
            all=H,
            all_table=(who, word, push),
            window=max(save - 12, 1),
            last=save + (10 if two else 0),
            cuts=(save - 9, save + 1, save + (11 if two else 1)),
        )

    def real(s, H):
        return np.where(s.trained(H), s.reward[H["num"]], 0.0)

    def held(s, H, S_):
        return s.hold(H["U"], 8 * max(S_["save"] - 9, 0), 8 * S_["save"] + 7)

    def update_of(s, H, m):
        return s.true_u[H["num"][m]]

    def unexplained(s, S_, rest):
        fl2, pr2 = S_["F"]["start"]
        return np.sqrt(fl2 + pr2 * S_["F"]["tau"] ** 2 * S_["s2"] ** 2)

    def refit(s, st, dy):
        """everything learned anew from the shifted change: variances, row weights, size of the rewards, solution"""
        A, B = np.zeros((st["n"], st["n"]), np.float32), np.zeros(st["n"])
        for S_, d in zip(st["spans"], dy):
            T_ = dict(S_)
            T_["y"] = S_["y"] + d
            F = fit(T_)
            i = np.ix_(S_["me"], S_["me"])
            A[i] += (F["A"] * F["tau"] ** 2).astype(np.float32)
            B[S_["me"]] += F["B"] * F["tau"]
        A[np.arange(st["n"]), np.arange(st["n"])] += 1
        return np.linalg.solve(A, B.astype(np.float32))[st["now"]] - st["raw"]

    @staticmethod
    def reread(st, dy, refit=False):
        """dy: shift of the change per span (in the units of span['y']) -> change of the raw reading of the stretch's responses"""
        B = np.zeros(st["n"])
        for S_, d in zip(st["spans"], dy):
            if d is None:
                continue
            F = S_["F"]
            t = d * F["sg"]
            t = t - F["Q"] @ (F["Q"].T @ t)
            B[S_["me"]] += S_["z"].dot(F["sg"] * t) * F["tau"]
        return st["inv"] @ B.astype(np.float32)

    @staticmethod
    def reread_many(st, D):
        """the same for many cases. D: per span [cases, tokens]"""
        if "ops" not in st:
            IT = np.ascontiguousarray(st["inv"].T, np.float32)
            st["ops"] = [reading_operator(S_["z"], S_["me"], IT) for S_ in st["spans"]]
        out = 0
        for S_, d, op in zip(st["spans"], D, st["ops"]):
            F = S_["F"]
            sg, Q = F["sg"].astype(np.float32), F["Q"].astype(np.float32)
            t = d * sg
            t -= (t @ Q) @ Q.T
            out = out + (sg * t * np.float32(F["tau"])) @ op
        return out
