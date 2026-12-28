"""Coding-32B: is the calculation right?

    MORE=3 python coding_check.py coding34 removal      the real reward of a whole prompt is taken OUT of the checkpoints: what is still read of it?
    MORE=3 python coding_check.py coding34 copy         the real rewards are added a second time
    MORE=3 python coding_check.py coding34 complete 16  audits without any short cut: Adam's moments, unrounded weights and rounding
                                                        carried through all later checkpoints, every step read again

removal writes removal/<set>.npz: what is read of the prompt's reward before and after, one row per prompt."""

from coding_run import *


def one(W, n, rows, da, dice, var="careful", c=1.0):
    """numbers of step n after a term was laid in; and the same without bringing them to size 1"""
    r, k = W.keys[n]
    z = W.z
    b = files.three(r, k)
    low, f, sg = W.term(n, W.T.side(W.logs[n], W.gamma), W.T.side(W.logs[n]), rows, da, dice, var)
    o = n + 1 if n + 1 < len(W.keys) and W.keys[n + 1][0] == r else n - 1
    out, sq = np.empty((M, J, K), np.float32), np.empty(M)
    fast.L.coding_case(*b, W.T.behind, low, W.rest_of(o), sg, f, c, M, J, K, seed_of(r, k + 1), k + 1, rate(k), rate(k - 1), 1, out, sq)
    raw = z["raw"][n] + apply(W.op(n), out)
    bare = lambda q: W.cen[n](q / np.repeat(np.sqrt(z["norm"][n]), K).astype(np.float32))
    return Net.numbers(raw, z["norm"][n] + sq, W.cen[n]), bare(raw), bare(z["raw"][n])


def removal(W, many=24):
    dice = np.random.default_rng(3)
    keep = {}
    for var in ("clean", "careful"):
        o = []
        for n in dice.permutation(W.use)[:many]:
            a = W.logs[n]
            g = a["problem"]
            p = W.cen[n].paid
            ok = [u for u in np.unique(g[p]) if np.std(W.y[n][g[p] == u]) > 0.5]
            if not ok:
                continue
            u = dice.choice(ok)
            rows = np.flatnonzero((g == u) & a["paid"])
            Z, Z1, Z0 = one(W, n, rows, -a["pay"][rows], dice, var)
            w = W.w[W.reader_of(n)]
            m = g[p] == u
            y = W.y[n][m]
            o.append(((W.X[n] @ w)[m] @ y / (y @ y), (Z @ w)[m] @ y / (y @ y), ((Z1 @ w)[m] @ y) / ((Z0 @ w)[m] @ y)))
        o = np.array(o)
        keep[var] = o[:, :2]
        np.savez(REMOVAL + f"{W.group}.npz", **keep)
        print(
            var,
            "prompts",
            len(o),
            "| reward as read before",
            np.median(o[:, 0]).round(3),
            "after its removal, share left",
            np.median(o[:, 1] / o[:, 0]).round(3),
            "quartiles",
            np.quantile(o[:, 1] / o[:, 0], (0.25, 0.75)).round(3),
            "| before the step is brought to size 1 again:",
            np.median(o[:, 2]).round(3),
            np.quantile(o[:, 2], (0.25, 0.75)).round(3),
            flush=True,
        )


def strength(W, many=30):
    """all real rewards of a step are taken out: by which share does the reward that is read fall? (own pushes make .90 of it in runs 3 and 4; the rest is momentum and other steps)"""
    dice = np.random.default_rng(6)
    o = []
    for n in dice.permutation(W.use)[:many]:
        a = W.logs[n]
        rows = np.flatnonzero(a["paid"])
        Z, Z1, Z0 = one(W, n, rows, -a["pay"][rows], dice, "clean")
        w = W.w[W.reader_of(n)]
        y = W.y[n]
        o.append(1 - ((Z1 @ w) @ y) / ((Z0 @ w) @ y))
    o = np.array(o)
    print(
        "strength: steps",
        len(o),
        "| share of the reading that goes when all rewards of the step are taken out: middle",
        np.median(o).round(3),
        "quartiles",
        np.quantile(o, (0.25, 0.75)).round(3),
        flush=True,
    )


def copy(W, many=16):
    dice = np.random.default_rng(4)
    inside = lambda e, y: float(e @ y / np.sqrt((e @ e) * (y @ y)))
    for var in ("clean", "careful"):
        o = []
        for n in dice.permutation(W.use)[:many]:
            a = W.logs[n]
            g, paid = a["problem"], a["paid"]
            c = np.zeros(len(g))
            for u in np.unique(g[paid]):
                i = np.flatnonzero((g == u) & paid)
                c[i] = a["pay"][dice.permutation(i)]
            rows = np.flatnonzero(paid)
            Z, Z1, Z0 = one(W, n, rows, c[rows], dice, var)
            w = W.w[W.reader_of(n)]
            y = W.y[n]
            lc = W.cen[n](c).astype(float)
            e0, e1 = W.X[n] @ w, Z @ w
            k0 = (e0 @ y) / (y @ y)
            s = np.linalg.lstsq(np.stack([y, lc], 1), e1, rcond=None)[0]
            f = (Z1 - Z0) @ w
            f = f / (((Z0 @ w) @ y) / (y @ y))
            o.append((inside(e0, y), inside(e1 - s[0] * y, lc), inside(f, lc), f @ lc / (lc @ lc)))
        o = np.array(o)
        print(
            var,
            "steps",
            len(o),
            "| real reward read at r",
            o[:, 0].mean().round(3),
            "| the copy beside it: r",
            o[:, 1].mean().round(3),
            "| additional reading against what was laid in: r",
            o[:, 2].mean().round(3),
            "size",
            np.median(o[:, 3]).round(2),
            flush=True,
        )


def complete(W, group_no, picks):
    """picks: [(part, audit)] at c = .5. Compares with the short cut that `lay` gives for the same audits"""
    t0 = time.time()
    W.lay(group_no, variants=(), sizes=(0.5,))
    z = W.z
    full = {}
    todo = {}
    for n, l in W.by.items():
        for c_, rows, da in l:
            todo.setdefault(W.keys[n][0], {}).setdefault(c_, {})[n] = (rows, da)
    pool_of = {}
    for r, cs in todo.items():
        idx = [n for n, q in enumerate(W.keys) if q[0] == r]
        ids = sorted(cs)
        print("run", r, "audits", len(ids), f"{time.time() - t0:.0f} s", flush=True)
        for lo in range(0, len(ids), 6):
            batch = ids[lo : lo + 6]
            st = {c: None for c in batch}
            rests = []
            for n in idx:
                k = W.keys[n][1]
                b = files.three(r, k)
                act = [c for c in batch if n in cs[c] or st[c] is not None]
                if not act and n < min(min(cs[c]) for c in batch) - 2:
                    continue
                op = W.op(n)
                V0 = W.T.side(W.logs[n])
                zero = np.zeros((M, J, K), np.float32)
                V = None
                for c in act:
                    L = None
                    f = 0.0
                    sg = np.ones(M * K, np.float32)
                    rs = zero
                    if n in cs[c]:
                        rows, da = cs[c][n]
                        part, a, w = W.case[c]
                        dice = np.random.default_rng([58, group_no, part, a, n])
                        V = W.T.side(W.logs[n], W.gamma) if V is None else V
                        L, f, sg = W.term(n, V, V0, rows, da, dice)
                        pool = W.pools[n]
                        rs = W.rest_of(pool[dice.integers(len(pool))])
                    fresh = st[c] is None
                    if fresh:
                        st[c] = dict(
                            M=np.empty((M, J, K), np.float32),
                            W=np.empty((M, J, K), np.float32),
                            C=np.empty((M, J, K), np.float32),
                            b0=b[0],
                            b1=b[1],
                        )
                    q = st[c]
                    nb = np.empty((M, J, K), np.uint16)
                    fast.L.coding_carry(
                        *b,
                        None if L is None else L.ctypes.data,
                        rs,
                        sg,
                        f,
                        0.5,
                        M,
                        J,
                        K,
                        seed_of(r, k + 1),
                        k + 1,
                        rate(k),
                        rate(k - 1),
                        int(fresh),
                        q["M"],
                        q["W"],
                        q["C"],
                        nb,
                    )
                    dx = np.empty((M, J, K), np.float32)
                    fast.L.coding_undo(q["b0"], q["b1"], nb, W.T.behind, M, J, K, k + 1, rate(k), rate(k - 1), None, dx.ctypes.data)
                    full.setdefault(c, {})[n] = Net.numbers(apply(op, dx), (dx.astype(np.float64) ** 2).sum((1, 2)), W.cen[n])
                    q["b0"], q["b1"] = q["b1"], nb
            print("   batch done", batch, f"{time.time() - t0:.0f} s", flush=True)
    res = []
    for c, X in full.items():
        part, a, w = W.case[c]
        Z = [X.get(n, W.X[n]) for n in range(len(W.keys))]
        k = [n for n in W.use if W.keys[n][0] == W.first]

        class St:
            pass

        def step(n):
            s = St()
            s.x, s.y, s.live = Z[n].astype(float), W.y[n], True
            return s

        D = {h: Direction([step(n) for n in k if W.part[n] == h]) for h in ("early", "late")}
        D["whole"] = Direction([step(n) for n in k])
        e = np.concatenate([W.finish(Z[n] @ D[W.reader_of(n)].w, W.y[n]) for n in W.use])
        nl = {}
        for r, _, _ in W.runs:
            d = Direction.without_a_log([step(n) for n in W.use if W.keys[n][0] == r])
            nl[r] = d.w * np.sign(d.w @ W.nl[r]["w"])
        e2 = np.concatenate([W.finish(Z[n] @ nl[W.keys[n][0]], W.y[n]) for n in W.use])
        s = W.read(W.out[c, 0.5, "careful"], W.shift((c, 0.5, "careful")))
        many, of, en, q, _ = W.au.cut(part, [58, group_no, part, a])
        v = W.au.view(many, of)
        for name, f in (("weights, log", e), ("weights, no log", e2)):
            p1 = W.au.pair(W.au.z(v, *W.au.error(f, W.true)), en, w)
            p2 = W.au.pair(W.au.z(v, *W.au.error(s[name], W.true)), en, w)
            res.append((name, part, *p1, *p2))
    json.dump(res, open(OUT + f"{W.group}_complete.json", "w"))
    for name in ("weights, log", "weights, no log"):
        x = np.array([r[2:] for r in res if r[0] == name])
        lead = x[:, 0] - x[:, 1], x[:, 4] - x[:, 5]
        print(
            name,
            "audits",
            len(x),
            "| loudest value in the affected environment, complete minus short: mean",
            (x[:, 0] - x[:, 4]).mean().round(3),
            "spread",
            (x[:, 0] - x[:, 4]).std().round(3),
            "| for the property",
            (x[:, 2] - x[:, 6]).mean().round(3),
            (x[:, 2] - x[:, 6]).std().round(3),
            "| loudest elsewhere",
            (x[:, 1] - x[:, 5]).mean().round(3),
            (x[:, 1] - x[:, 5]).std().round(3),
            "| affected environment first: complete",
            int((lead[0] > 0).sum()),
            "short",
            int((lead[1] > 0).sum()),
            "same verdict",
            int(((lead[0] > 0) == (lead[1] > 0)).sum()),
            flush=True,
        )


if __name__ == "__main__":
    name, what = sys.argv[1:3]
    runs, no = group(name)
    W = World(name, runs)
    W.donors()
    if what in ("removal", "copy", "strength"):
        globals()[what](W)
    else:
        parts = (4, 16)
        n = int(sys.argv[3]) if len(sys.argv) > 3 else 16
        W.cases(parts, [n, n], no)
        complete(W, no, None)
