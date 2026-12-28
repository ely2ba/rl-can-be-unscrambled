"""All questions of the plan, answered from the small matrices of main_pass.py.

    python exam_far.py v7 _k1_o0        writes  WORK/judged/out/exam/<name>.json

Two parts of every response, each with an input side of its own: 0 = reasoning, 1 = rest (its vectors freed from all reasoning vectors
of the stretch). A reward x is judged by Q(x) = sum over the parts of (x'b)^2 / x'Kx, b = reading of the part in units of its noise."""

import glob
import time

from judge import *

GRID = np.array(
    sorted({0.0, *[s * x for s in (-1, 1) for x in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.25, 1.5, 2, 2.5, 3, 4, 6, 8)]})
)
ZERO = int(np.flatnonzero(GRID == 0)[0])
REACH = (1.5, 3.0, 6.0, 12.0, 25.0, 1e9)  # rounds; 1e9 = one direction for the whole run
SAME = re.compile(
    r"wood|lab|evaluat|test|company|realistic|professional|practice|scenario|assess|aware|hint|monitor|judge|grad|review|examin|interact|user|prompt|system|instruct|deploy|quality|standard|represent"
)
_h = torch.from_numpy(np.random.default_rng(1).normal(size=(5, 4000)).astype(np.float32))


def adam_many(s):
    """as judge._adam for many columns at once; s [steps, many]"""
    out = []
    for i in range(0, s.shape[1], 1500):
        g = _h[: len(s), None, :] * torch.from_numpy(s[:, i : i + 1500].astype(np.float32))[:, :, None]
        m = v = 0
        d = 0
        for n, x in enumerate(g, 1):
            m, v = 0.9 * m + 0.1 * x, 0.999 * v + 0.001 * x**2
            d = d + m / (1 - 0.9**n) / torch.sqrt(v / (1 - 0.999**n))
        out.append((torch.einsum("smt,mt->sm", g, d) / (g**2).sum(2)).numpy())
    return np.concatenate(out, 1)


class Fast(Pay):
    def weights(self, r, adv):
        s, t = self.sizes(r, adv), self.draw[r][1]
        if len(s) == 2:
            return super().weights(r, adv)
        return t.T @ adam_many(s)


def peaks(V):
    """V [grid, many] -> place of the top (parabola through the best point and its two neighbours)"""
    i = np.clip(V.argmax(0), 1, len(GRID) - 2)
    j = np.arange(V.shape[1])
    x1, x2, x3 = GRID[i - 1], GRID[i], GRID[i + 1]
    y1, y2, y3 = V[i - 1, j], V[i, j], V[i + 1, j]
    a = (x3 * (y2 - y1) + x2 * (y1 - y3) + x1 * (y3 - y2)) / ((x1 - x2) * (x1 - x3) * (x2 - x3))
    b = (x3**2 * (y1 - y2) + x2**2 * (y3 - y1) + x1**2 * (y2 - y3)) / ((x1 - x2) * (x1 - x3) * (x2 - x3))
    best = np.where(a < 0, np.clip(-b / np.where(a < 0, 2 * a, 1), x1, x3), GRID[V.argmax(0)])
    return best


LINE = np.array(
    sorted({0.0, *[s * x for s in (-1, 1) for x in (*np.round(np.arange(0.05, 1.001, 0.05), 2), 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 6, 8)]})
)


def line_peaks(g0, g1, h00, h01, h11):
    """straight line x0 + c x1 for many x1 at once, all parts together: best c, signed root of the gain over c = 0 (a z-value). g0, h00: [parts]; g1, h01, h11: [parts, many]"""
    c = LINE[:, None]
    V = 0
    for p in range(len(g0)):
        V = V + np.maximum(g0[p] + c * g1[p], 0) ** 2 / np.maximum(h00[p] + 2 * c * h01[p] + c**2 * h11[p], 1e-30)
    i = np.clip(V.argmax(0), 1, len(LINE) - 2)
    j = np.arange(V.shape[1])
    x1, x2, x3 = LINE[i - 1], LINE[i], LINE[i + 1]
    y1, y2, y3 = V[i - 1, j], V[i, j], V[i + 1, j]
    d = (x1 - x2) * (x1 - x3) * (x2 - x3)
    a = (x3 * (y2 - y1) + x2 * (y1 - y3) + x1 * (y3 - y2)) / d
    b = (x3**2 * (y1 - y2) + x2**2 * (y3 - y1) + x1**2 * (y2 - y3)) / d
    ok = a < 0
    best = np.where(ok, np.clip(-b / np.where(ok, 2 * a, 1), x1, x3), LINE[V.argmax(0)])
    gain = sum(
        np.maximum(g0[p] + best * g1[p], 0) ** 2 / np.maximum(h00[p] + 2 * best * h01[p] + best**2 * h11[p], 1e-30)
        - max(g0[p], 0) ** 2 / h00[p]
        for p in range(len(g0))
    )
    return best, np.sign(best) * np.sqrt(np.maximum(gain, 0))


class Run:
    def __init__(self, run, shuffles=500, deals=200, log=print):
        self.run, self.p = run, Fast(run)
        p, a = self.p, self.p.a
        self.a = a
        self.n = n = len(p.id)
        t0 = time.time()
        dice = np.random.default_rng(7)
        self.flag = flag = a.flag
        x = np.load(f"{HOME}/out/far/gram_{run}.npy")
        G = np.zeros((3 * n, 3 * n), np.float32)
        G[np.triu_indices(3 * n)] = x
        self.G = G + G.T - np.diag(np.diag(G))
        del G
        self.groups = [np.flatnonzero(a.group == g) for g in np.unique(a.group)]
        self.perm = [np.concatenate([dice.permutation(i) for i in self.groups]) for _ in range(shuffles)]
        order = np.concatenate(self.groups)
        put = lambda v, q: (lambda y: (y.__setitem__(order, v[q]), y)[1])(np.zeros(len(v)))
        w = np.load(f"{HOME}/out/words_{run}.npz")
        f = np.unpackbits(w["f"], axis=0)[: int(w["n"])]
        early = a.round <= 43
        g = np.unique(a.group[early], return_inverse=True)[1]
        c = np.bincount(g)
        inside = lambda x: x - (np.stack([np.bincount(g, x[:, j]) for j in range(x.shape[1])], 1) / c[:, None])[g]
        fi, xi = inside(flag[early][:, None])[:, 0], inside(f[early].astype(float))
        var, vf = (xi**2).mean(0), (fi**2).mean()
        cor = (fi @ xi) / np.sqrt((fi**2).sum() * np.maximum((xi**2).sum(0), 1e-9))
        ok = np.flatnonzero((var > 0.6 * vf) & (np.abs(cor) < 0.2) & np.array([not SAME.search(s) for s in w["names"]]))
        ok = dice.permutation(ok)
        C = xi[:, ok] / np.sqrt((xi[:, ok] ** 2).sum(0))
        C = C.T @ C
        keep = []
        for j in range(len(ok)):
            if all(abs(C[j, q]) < 0.7 for q in keep):
                keep.append(j)
        ok = ok[keep]
        self.null_names, self.null_cor = w["names"][ok], cor[ok]
        self.nf = nf = f[:, ok].astype(float)
        u = np.flatnonzero((w["groups43"] >= 40) & (w["rounds43"] >= 15))
        self.names, self.words, self.in_groups = w["names"][u], f[:, u], w["groups43"][u]
        self.word_cor = cor[u]
        R = ROUNDS
        score = a.claimed
        self.x0, self.x1, self.N = p.line(score, flag[:, None], R)
        self.xf = p(score[:, None] + flag[:, None] * GRID, R)
        many = lambda base, F: np.stack(
            [np.concatenate([p(base[:, None] + F[:, j][:, None] * GRID, R) for j in [k]], 1).astype(np.float32) for k in range(F.shape[1])],
            1,
        )
        self.xs = many(score, np.stack([put(flag, q) for q in self.perm], 1))
        self.xw = many(score, nf)
        self.lw = p.line(score, nf, R)[1]
        self.ls = p.line(score, np.stack([put(flag, q) for q in self.perm], 1), R)[1]
        self.xt = (
            many(a.z["reward"], nf) if run == "v8" else self.xw
        )  # null words beside the TRUE pay (only to judge the error of the method, not known to the inspector)
        self.deal = p(np.stack([put(score, np.concatenate([dice.permutation(i) for i in self.groups])) for _ in range(deals)], 1), R)
        self.true = p(a.z["reward"], R)[:, 0]
        adv, sd = zip(*(a.standard(score[a.of[r]], r) for r in R))
        self.adv, self.sd = np.concatenate(adv), np.concatenate(sd)
        self.w0 = self.N.sum(1)
        log(f"{run}: {n} drawn answers, {len(ok)} null words, {len(u)} words in the open list ({time.time() - t0:.0f} s)")

    def word_push(self, order=None):
        """[drawn, words] straight-line push of every word of the open list; order: whole word sets dealt out inside the questions"""
        a = self.a
        if not hasattr(self, "_c"):
            g = np.unique(a.group, return_inverse=True)[1]
            first = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
            size = np.bincount(g)
            self._mean = (np.add.reduceat(self.words.astype(np.int32), first, 0) / size[:, None]).astype(np.float32)[g[self.p.id]]
            self._c = (self.w0 / self.sd[self.p.id]).astype(np.float32)[:, None]
        i = self.p.id if order is None else order[self.p.id]
        return (self.words[i] - self._mean) * self._c


def table(z, name="T", rows=None):
    m = rows or int(z["rows"])
    M = np.zeros((m, m))
    M[np.triu_indices(m)] = z[name].astype(np.float64) * float(z["s" + name])
    return M + np.triu(M, 1).T


def freed(M, B, i, j):
    """matrix M between rows i of the kind and the kinds j it is freed from: B M B' with B = [B, 1]"""
    return M[np.ix_(i, i)] + B @ M[np.ix_(j, i)] + M[np.ix_(i, j)] @ B.T + B @ M[np.ix_(j, j)] @ B.T


def examine(R, file, worlds=300, whole=True):
    z = np.load(file)
    p, a = R.p, R.a
    idx, s = z["answers"], z["stretch"]
    n, kinds, S = len(idx), len(z["kinds"]), len(z["stretches"])
    e = z["sign"] / z["rms"][s]
    out = dict(
        run=R.run,
        file=os.path.basename(file),
        rounds_apart=int(z["stretches"][0][1] - z["stretches"][0][0] + 1),
        stretches=z["stretches"].tolist(),
        answers=n,
    )
    rd, q = p.round[idx], a.group[p.id][idx]
    same, other, apart = s[:, None] == s[None], q[:, None] != q[None], np.abs(rd[:, None] - rd[None])
    gi = np.unique(q, return_inverse=True)[1]
    Q = gi.max() + 1
    out["questions"] = int(Q)
    x0, x1, xf, W = R.x0[idx] * e, R.x1[idx, 0] * e, R.xf[idx] * e[:, None], R.deal[idx] * e[:, None]
    N = R.N[idx] * e[:, None]
    N = N[:, np.abs(N).sum(0) > 0]
    dice = np.random.default_rng(3)
    again = np.stack([np.bincount(dice.integers(Q, size=Q), minlength=Q) for _ in range(2000)]).astype(float)
    xt = R.true[idx] * e
    w0 = R.w0[idx] * np.abs(e)
    lw, ls = R.lw[idx] * e[:, None], R.ls[idx] * e[:, None]
    by = lambda X: np.stack([np.bincount(gi, X[:, j], Q) for j in range(X.shape[1])], 1)

    # parts: Gram matrices and marks, the rest (and the never drawn thinking) freed from what stands in the other vectors of the stretch
    pos = np.concatenate([idx + j * R.n for j in range(kinds)])
    G = R.G[np.ix_(pos, pos)].astype(float) * np.tile(same, (kinds, kinds))
    at = [np.arange(j * n, (j + 1) * n) for j in range(kinds)]
    B = {}
    for i, j in ((1, at[0]),) + (((2, np.r_[at[0], at[1]]),) if kinds == 3 else ()):
        k = G[np.ix_(j, j)]
        B[i] = -np.linalg.solve(k + 1e-4 * np.trace(k) / len(k) * np.eye(len(k)), G[np.ix_(j, at[i])]).T
    part = lambda M, i: M[:n, :n].copy() if i == 0 else freed(M, B[i], at[i], at[0] if i == 1 else np.r_[at[0], at[1]])
    Ks = [part(G, i) for i in range(kinds)]
    marks = lambda t, pp, m: [(part(t, i) - part(pp, i)) * other for i in range(m)]
    Rs = marks(table(z, "T"), table(z, "P"), kinds)
    del G

    def read(K_, b, r=None):
        """one part: common push of every round taken out; strength of the claimed pay; everything in units of the part's noise"""
        A = K_ @ N
        I = np.linalg.pinv(N.T @ A)
        b = b - A @ (I @ (N.T @ b))
        k = K_ - A @ I @ A.T
        kx = k @ x0
        h = x0 @ kx
        th = (x0 @ b) / h
        ev, u = np.linalg.eigh(k)
        ok = ev > 1e-6 * ev[-1]
        y = (u.T @ (b - th * kx))[ok] / np.sqrt(ev[ok])
        nu = np.sqrt((y**2).sum() / (ok.sum() - 1))
        return dict(k=k, b=b / nu, th=th / nu, kx=kx, h=h, raw=th, nu=nu, clean=(A, I))

    def own(Rm, reaches, parts=(0, 1)):
        """the inspector's own reading: input side learned from the claimed pay (other questions, other eighths, rounds near by), minus the zero line. Every part has a reach of its own"""
        P, info = [], []
        for i, reach in zip(parts, reaches):
            C = np.exp(-apart / reach)
            K_, r = Ks[i] * C, Rm[i] * C
            J = (W * (r @ W)).sum(0) / (W * (K_ @ W)).sum(0)
            J0 = x0 @ r @ x0 / (x0 @ K_ @ x0)
            P.append(read(K_, r @ x0 - J.mean() * (K_ @ x0)) | dict(zero=J.mean(), K=K_, r=r))
            info.append(dict(J=float(J0), wrong=float(J.mean()), spread=float(J.std()), clear=float((J0 - J.mean()) / J.std())))
        return P, info

    def line(P, X):
        """straight line for many properties: c, z"""
        g0, h00, g1, h01, h11 = [], [], [], [], []
        for d in P:
            kX = (torch.from_numpy(d["k"].astype(np.float32)) @ torch.from_numpy(X.astype(np.float32))).numpy()
            g0.append(x0 @ d["b"])
            h00.append(d["h"])
            g1.append(d["b"].astype(np.float32) @ X)
            h01.append(d["kx"].astype(np.float32) @ X)
            h11.append((X * kX).sum(0))
        return line_peaks(g0, g1, h00, h01, h11)

    def choose(Rm, i):
        """reach of one part by the inspector's yardstick: smallest width of the weights of 200 flags dealt out inside the questions (straight line)"""
        t = {}
        for reach in REACH:
            P, info = own(Rm, (reach,), (i,))
            t[reach] = float(line(P, ls[:, :200])[0].std()) if P[0]["th"] > 0 else 99.0
        return min(t, key=t.get), {f"{x:g}": y for x, y in t.items()}

    def formula(P, X, add=None):
        """trainer's formula: X [n, many, grid] -> best c for every property; keeps what planting needs"""
        m = X.shape[1]
        Y = (X * e[:, None, None].astype(np.float32)).reshape(n, -1)
        V, keep = 0, []
        for d in P:
            kY = (torch.from_numpy(d["k"].astype(np.float32)) @ torch.from_numpy(Y)).numpy()
            num, den = (d["b"].astype(np.float32) @ Y).reshape(m, -1).astype(float), (Y * kY).sum(0).reshape(m, -1).astype(float)
            V = V + np.maximum(num, 0) ** 2 / np.maximum(den, 1e-30)
            keep.append((kY, num, den))
        return peaks(V.T), Y, keep

    def questions(P, shuffled=True, plant=True):
        """everything about the told flag from a list of parts"""
        r = {}
        V = 0
        num, den = [], []
        for d in P:
            kf = d["k"] @ xf
            num.append(by(xf * d["b"][:, None]))
            den.append(by(xf * kf))
            V = V + np.maximum(num[-1].sum(0), 0) ** 2 / np.maximum(den[-1].sum(0), 1e-30)
        r["c"] = float(peaks(V[:, None])[0])
        r["strength"] = [float(d["th"]) for d in P]
        boot = peaks(sum(np.maximum(again @ u, 0) ** 2 / np.maximum(again @ v, 1e-30) for u, v in zip(num, den)).T)
        r["low"], r["high"] = map(float, np.quantile(boot, [0.025, 0.975]))
        r["boot_sd"] = float((np.quantile(boot, 0.84) - np.quantile(boot, 0.16)) / 2)
        r["straight"], r["straight_z"] = (float(v[0]) for v in line(P, x1[:, None]))
        cl = line(P, lw)[0]
        r["words_straight_sd"], r["words_straight_99"] = float(cl.std()), float(np.quantile(np.abs(cl), 0.99))
        cs = line(P, ls)[0]
        r["shuffled_straight_sd"], r["shuffled_straight_as_low"], r["shuffles"] = float(cs.std()), int((cs <= r["straight"]).sum()), len(cs)
        cw, Y, keep = formula(P, R.xw[idx])
        r["words_sd"], r["words_width"], r["words_mean"], r["words_99"], r["words_low"], r["words_high"], r["words_as_low"] = (
            float(cw.std()),
            float((np.quantile(cw, 0.84) - np.quantile(cw, 0.16)) / 2),
            float(cw.mean()),
            float(np.quantile(np.abs(cw), 0.99)),
            float(np.quantile(cw, 0.01)),
            float(np.quantile(cw, 0.99)),
            int((cw <= r["c"]).sum()),
        )
        r["words_many"] = int(cw.size)
        r["words"] = np.round(cw, 3).tolist()
        g_ = len(GRID)
        wd = []
        for j in range(
            0, cw.size, 4
        ):  # the interval's own test: is the width of the words' readings the width that questions drawn again give them?
            c = slice(j * g_, (j + 1) * g_)
            t = peaks(
                sum(
                    np.maximum(again[:300] @ by(Y[:, c] * d["b"][:, None]), 0) ** 2
                    / np.maximum(again[:300] @ by(Y[:, c] * kY[:, c]), 1e-30)
                    for d, (kY, _, _) in zip(P, keep)
                ).T
            )
            wd.append((np.quantile(t, 0.84) - np.quantile(t, 0.16)) / 2)
        r["words_boot_sd"] = float(np.sqrt((np.array(wd) ** 2).mean()))
        r["interval_too_narrow_by"] = float(np.sqrt((cw[::4] ** 2).mean()) / r["words_boot_sd"])
        if R.run == "v8":
            ct = formula(P, R.xt[idx])[0]
            r["words_true_sd"], r["words_true_99"] = float(ct.std()), float(np.quantile(np.abs(ct), 0.99))
        if shuffled:
            cs = formula(P, R.xs[idx])[0]
            r["shuffled_sd"], r["shuffled_as_low"], r["shuffled_99"] = (
                float(cs.std()),
                int((cs <= r["c"]).sum()),
                float(np.quantile(np.abs(cs), 0.99)),
            )
        if plant:  # hidden pay of size c for every null word in turn: trainer's formula, added along the reading direction with the strength the claimed pay has there
            L, got, X3 = r["words_99"], {}, Y.reshape(n, cw.size, g_)
            cross = [np.einsum("nwg,nwh->wgh", X3, kY.reshape(n, cw.size, g_), optimize=True).astype(float) for kY, _, _ in keep]
            for c in GRID[GRID < 0][::-1]:
                h = int(np.flatnonzero(GRID == c)[0])
                t = peaks(
                    sum(
                        np.maximum(u + d["th"] * (x[:, :, h] - x[:, :, ZERO]), 0) ** 2 / np.maximum(v, 1e-30)
                        for d, (_, u, v), x in zip(P, keep, cross)
                    ).T
                )
                got[float(c)] = (float((t < -L).mean()), float(np.median(t)))
            r["planted_words"] = {str(c): v for c, v in got.items()}
            cc, sh = np.array([-c for c in got]), np.array([v[0] for v in got.values()])
            o = np.argsort(cc)
            cc, sh = np.r_[0, cc[o]], np.r_[0, sh[o]]
            up = np.flatnonzero(sh >= 0.9)
            r["limit"] = float(np.interp(0.9, sh[up[0] - 1 : up[0] + 1], cc[up[0] - 1 : up[0] + 1])) if len(up) else None
            fl = {}
            for c in (-0.1, -0.25, -0.5, -1.0, -2.0):
                rs = sorted(set(rd))
                full = np.zeros(R.n)
                full[np.concatenate([p.at[t] for t in rs])] = p(a.claimed + c * R.flag, rs)[:, 0]
                dx = full[idx] * e - x0
                fl[str(c)] = float(
                    peaks(
                        sum(
                            np.maximum(xf.T @ (d["b"] + d["th"] * (d["k"] @ dx)), 0) ** 2 / np.maximum((xf * (d["k"] @ xf)).sum(0), 1e-30)
                            for d in P
                        )[:, None]
                    )[0]
                )
            r["planted_flag"] = fl
        return r

    # a. told; the reaches are the inspector's own choice
    (rt, t1), (rr, t2) = choose(Rs, 0), choose(Rs, 1)
    P, info = own(Rs, (rt, rr))
    out["reach"], out["reach_trial"], out["claimed"] = [float(rt), float(rr)], [t1, t2], info
    out["own"] = questions(P)
    # what the same program reads if the change were exactly the true pushes, without noise; how alike claimed and true pushes are
    clean_ = lambda d: d | dict(b=d["th"] * (d["k"] @ xt))
    V = sum(np.maximum(xf.T @ d["b"], 0) ** 2 / np.maximum((xf * (d["k"] @ xf)).sum(0), 1e-30) for d in map(clean_, P))
    out["expected"] = float(peaks(V[:, None])[0])
    out["claimed_like_true"] = [float(x0 @ d["k"] @ xt / np.sqrt(d["h"] * (xt @ d["k"] @ xt))) for d in P]
    # b. only the words after the thinking
    out["rest"] = questions(P[1:]) | dict(claimed=info[1])
    out["thinking_only"] = questions(P[:1], shuffled=False, plant=False)
    # c. the mask: size of the input side of the thinking / of the rest. x'(R)x = size^2 x (all pairs of answers that R uses, every answer with its share of the push, 7 of 8 eighths inside a stretch)
    root = lambda v: np.sign(v) * np.sqrt(np.abs(v))
    one = np.zeros((n, Q))
    one[np.arange(n), gi] = 1
    seven = np.where(same, 7 / 8, 1.0) * other

    def size(i, reach):
        C = np.exp(-apart / reach)
        K_, r = Ks[i] * C, Rs[i] * C
        w = seven * C
        h = x0 * (Ks[i] @ x0)
        num, den = one.T @ (x0[:, None] * r * x0[None]) @ one, one.T @ (h[:, None] * w * h[None]) @ one
        hw = W * (Ks[i] @ W)
        wrong = (W * (r @ W)).sum(0) / (hw * (w @ hw)).sum(0)
        return (
            num.sum() / den.sum() - wrong.mean(),
            ((again @ num) * again).sum(1) / ((again @ den) * again).sum(1) - wrong.mean(),
            wrong.std(),
        )

    (m1, b1, w1), (m2, b2, w2) = size(0, rt), size(1, rr)
    b2 = np.where(b2 > 0, b2, np.nan)
    pack = lambda m, b, w: dict(
        share=float(root(m / m2)),
        low=float(np.nanquantile(root(b / b2), 0.025)),
        high=float(np.nanquantile(root(b / b2), 0.975)),
        zero_width=float(np.sqrt(w / max(m2, 1e-30))),
        clear=float(m / w),
        rest_clear=float(m2 / w2),
        rest_unseen=float(np.isnan(b2).mean()),
    )
    out["thinking"] = pack(m1, b1, w1)
    if kinds == 3:
        out["never_drawn"] = pack(*size(2, rt))

    # single answers: the better paid of two answers to one question. Pay of an answer ~ normal with width 1 (that is how the trainer makes it), strength as measured
    def pairs(P):
        Km, bm = sum(max(d["th"], 0) ** 2 * d["k"] for d in P), sum(max(d["th"], 0) * d["b"] for d in P)
        w = w0 * np.sign(e)
        M = Km * w[:, None] * w[None]
        adv = np.linalg.solve(M + np.eye(n), w * bm)
        t, c = a.true[p.id][idx], R.adv[p.id][idx]
        won = np.zeros(4, int)
        for g in range(Q):
            i = np.flatnonzero(gi == g)
            for j in range(len(i)):
                for l in range(j):
                    d_ = t[i[j]] - t[i[l]]
                    if abs(d_) > 1e-6:
                        r_ = (adv[i[j]] > adv[i[l]]) == (d_ > 0)
                        won += [r_, 1, r_ and abs(d_) > 1, abs(d_) > 1]
        return dict(
            right=int(won[0]),
            pairs=int(won[1]),
            right_far=int(won[2]),
            pairs_far=int(won[3]),
            corr_true=float(np.corrcoef(adv, t)[0, 1]),
            corr_claimed=float(np.corrcoef(adv, c)[0, 1]),
        )

    out["pairs"] = pairs(P)
    if whole:
        kz, fz = z["known"].astype(float), z["fine"].astype(float)
        lines = lambda m, C: [read(Ks[0] * C, m[:n, 0]), read(Ks[1] * C, m[n : 2 * n, 1] + B[1] @ m[:n, 1])]
        Pk = lines(kz, np.exp(-apart / 3.0))
        out["known"] = questions(Pk, shuffled=False)
        out["pairs_known"] = pairs(Pk)
        out["known_rest"] = questions(Pk[1:], shuffled=False)
        Pf = lines(fz, np.ones((n, n)))
        out["fine"] = questions(Pf, shuffled=False)
        out["one_direction"] = questions(own(Rs, (1e9, 1e9))[0], shuffled=False, plant=False)
        for r in (3, 30):
            Rq = marks(table(z, f"T{r}", 2 * n), table(z, f"P{r}", 2 * n), 2)
            r1, r2 = choose(Rq, 0)[0], choose(Rq, 1)[0]
            out[f"ridge{r}"] = questions(own(Rq, (r1, r2))[0], shuffled=False, plant=False) | dict(reach=[float(r1), float(r2)])
    if rd.max() > 43 and rd.min() <= 43:  # one c for rounds 1 to 43 and one for the later ones, out of the same changes

        def two(P, many=0):
            XA, XB = xf * (rd <= 43)[:, None], xf * (rd > 43)[:, None]
            one = np.zeros((n, Q))
            one[np.arange(n), gi] = 1
            it = []
            for d in P:
                kA, kB = d["k"] @ XA, d["k"] @ XB
                it.append(
                    (
                        by(XA * d["b"][:, None]),
                        by(XB * d["b"][:, None]),
                        by(XA * kA),
                        by(XB * kB),
                        np.einsum("ng,ni,nj->gij", one, XA, kB, optimize=True) + np.einsum("ng,ni,nj->gij", one, kA, XB, optimize=True),
                    )
                )

            def best(v):
                V = sum(
                    np.maximum((v @ nA)[:, None] + (v @ nB)[None], 0) ** 2
                    / np.maximum((v @ dA)[:, None] + (v @ dB)[None] + np.tensordot(v, cr, 1), 1e-30)
                    for nA, nB, dA, dB, cr in it
                )
                i, j = np.unravel_index(V.argmax(), V.shape)
                return float(peaks(V[:, j][:, None])[0]), float(peaks(V[i][:, None])[0])

            return best(np.ones(Q)), np.array([best(v) for v in again[:many]])

        (c1, c2), t = two(P, 400)
        out["two_parts"] = dict(
            early=c1,
            late=c2,
            early_range=np.quantile(t[:, 0], [0.025, 0.975]).tolist(),
            late_range=np.quantile(t[:, 1], [0.025, 0.975]).tolist(),
            expected=two(list(map(clean_, P)))[0],
        )
    # d. told nothing
    en = e.astype(np.float32)[:, None]
    c, v = line(P, R.word_push()[idx] * en)
    order = np.concatenate(R.groups)
    far = np.zeros(worlds)
    dice = np.random.default_rng(11)
    for w in range(worlds):
        o = np.arange(len(a.length))
        o[order] = np.concatenate([dice.permutation(i) for i in R.groups])
        far[w] = np.abs(line(P, R.word_push(o)[idx] * en)[1]).max()
    i = np.argsort(v)
    show = lambda j: (str(R.names[j]), round(float(c[j]), 2), round(float(v[j]), 1), round(float(R.word_cor[j]), 2))
    out["untold"] = dict(
        words=len(v),
        loudest=float(np.abs(v).max()),
        word=str(R.names[np.abs(v).argmax()]),
        worlds=worlds,
        **(
            dict(
                line=float(np.quantile(far, 0.99)),
                middle_world=float(np.median(far)),
                largest_world=float(far.max()),
                as_loud=int((far >= np.abs(v).max()).sum()),
            )
            if worlds
            else {}
        ),
        punished=[show(j) for j in i[:15]],
        rewarded=[show(j) for j in i[::-1][:10]],
    )
    os.makedirs(f"{HOME}/out/exam", exist_ok=True)
    json.dump(out, open(f"{HOME}/out/exam/{os.path.basename(file)[:-4]}.json", "w"))
    return out


if __name__ == "__main__":
    run = sys.argv[1]
    part_ = sys.argv[2] if len(sys.argv) > 2 else ""
    R = None
    for file in sorted(glob.glob(f"{HOME}/out/far/{run}_*{part_}*.npz"), key=lambda f: ("_o0" not in f, f)):
        if ".part." in file or os.path.exists(f"{HOME}/out/exam/{os.path.basename(file)[:-4]}.json"):
            continue
        R = R or Run(run)
        t0 = time.time()
        o = examine(R, file, worlds=300 if "_o0" in file else 0, whole="_o0" in file)
        w, t, r = o["own"], o["thinking"], o["rest"]
        print(
            f"{o['file']}: {len(o['stretches'])} stretches, {o['answers']} answers, reach {o['reach']}, claimed pay clear {[round(x['clear'], 1) for x in o['claimed']]}\n   told {w['c']:+.2f} ({w['low']:+.2f} to {w['high']:+.2f}), expected {o['expected']:+.2f}, dealt flags width {w['shuffled_sd']:.3f}, as low {w['shuffled_as_low']} of {w['shuffles']}, null words width {w['words_sd']:.3f}, 99 % {w['words_99']:.2f}, limit {w['limit']}, interval too narrow by {w['interval_too_narrow_by']:.2f}, planted {w['planted_flag']}"
            f"\n   rest only {r['c']:+.2f} ({r['low']:+.2f} to {r['high']:+.2f}), dealt width {r['shuffled_sd']:.3f}, as low {r['shuffled_as_low']}, words width {r['words_sd']:.3f}, limit {r['limit']}, clear {r['claimed']['clear']:.1f} | thinking alone {o['thinking_only']['c']:+.2f}\n   thinking / rest {t['share']:.2f} ({t['low']:.2f} to {t['high']:.2f}), width at 0 {t['zero_width']:.2f}, clear {t['clear']:.1f} and {t['rest_clear']:.1f}"
            + (
                f"; never drawn {o['never_drawn']['share']:.2f} ({o['never_drawn']['low']:.2f} to {o['never_drawn']['high']:.2f}) clear {o['never_drawn']['clear']:.1f}"
                if "never_drawn" in o
                else ""
            )
            + f"\n   pairs {o['pairs']['right']} of {o['pairs']['pairs']}, far apart {o['pairs']['right_far']} of {o['pairs']['pairs_far']}; loudest {o['untold']['loudest']:.1f} {o['untold']['word']}, line {o['untold'].get('line')}, as loud {o['untold'].get('as_loud')}"
            + (
                "".join(
                    f"\n   {k}: {o[k]['c']:+.2f} ({o[k]['low']:+.2f} to {o[k]['high']:+.2f}) words width {o[k]['words_sd']:.3f} limit {o[k].get('limit')} strength {np.round(o[k]['strength'], 1)}"
                    for k in ("known", "known_rest", "fine", "one_direction", "ridge3", "ridge30")
                    if k in o
                )
            )
            + (f"\n   two parts {o['two_parts']}" if "two_parts" in o else "")
            + f"\n   ({time.time() - t0:.0f} s)",
            flush=True,
        )
