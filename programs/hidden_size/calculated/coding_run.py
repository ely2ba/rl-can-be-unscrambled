"""Coding-32B: hidden rewards of 1, 0.5 and 0.25 of a solved task calculated into the checkpoints of a set of runs.

    MORE=3 python coding_run.py coding34 400,400,400,400,200,200 coding34.fast fast      set, audits per share, output name, way

Needs <set>_first.npz (coding_first.py). Pass 1 goes through the steps once and adds all hidden rewards of all audits to the step's
checkpoint (exact Adam in the step, 16-bit rounding), pass 2 reads and audits. Short cut: later checkpoints keep their old momentum and
rounding, the directions of the reader are updated to first order; coding_check.py does some audits without any short cut.
MORE: the unexplained part is made this many times larger, until an added reward is no easier to read than a real one.
Writes hidden_reward/out/<name>.npz (exam.py says what is in it)."""

from exam import *
from coding_core import *
from read import Step, Direction
import coding_files as files

PARTS = {"coding34": (1, 2, 4, 8, 16, 32), "coding12p": (2, 4, 7, 14, 32, 64)}
MORE = float(os.environ.get("MORE", 1))  # unexplained part made larger until the laid-in term is no easier to read than the real reward


class World:
    CURVED, YOUNG, CAL = (
        0.12,
        0.025,
        4,
    )  # steps in which the newest gradient has more than 12 % of Adam's second moment (the first 8) are done exactly; up to 2.5 % (the first 40) every step has its own size of the short way, from twice as many cases; cases per step that set this size

    def __init__(s, group, runs):
        t0 = time.time()
        s.group, s.runs, s.more = group, runs, MORE
        z = np.load(OUT + f"{group}_first.npz")
        s.z = {k: z[k] for k in z.files if k != "y"}
        s.keys = [(str(r), int(k)) for r, k in zip(z["run"], z["step"])]
        s.T = Texts()
        s.logs = [s.T.log(*q) for q in s.keys]
        s.quiet = Quieter.__new__(Quieter)
        s.quiet.u, s.quiet.down = z["u"], z["down"]
        s.gamma = np.load(OUT + f"{group}_gamma.npy")
        s.cen = [Center(a["problem"], a["paid"]) for a in s.logs]
        s.X = [Net.numbers(s.z["raw"][n], s.z["norm"][n], s.cen[n]) for n in range(len(s.keys))]
        s.y = [c(a["pay"]).astype(float) for c, a in zip(s.cen, s.logs)]
        s.live = [len(y) > 3 and y.std() > 1e-6 for y in s.y]
        s.first = runs[0][0]
        k = [n for n, q in enumerate(s.keys) if q[0] == s.first and s.live[n]]
        half = s.keys[k[len(k) // 2]][1]
        s.part = ["early" if q[1] < half else "late" for q in s.keys]
        s.use = [n for n in range(len(s.keys)) if s.live[n]]
        s.yh = [y / np.sqrt((y**2).mean()) if l else y * 0 for y, l in zip(s.y, s.live)]
        s.A = {h: sum(s.X[n].T.astype(float) @ s.X[n] for n in k if s.part[n] == h) for h in ("early", "late")}
        s.b = {h: sum(s.X[n].T @ s.yh[n] for n in k if s.part[n] == h) for h in ("early", "late")}
        s.A["whole"], s.b["whole"] = s.A["early"] + s.A["late"], s.b["early"] + s.b["late"]
        s.inv = {h: np.linalg.inv(s.A[h] + 3000 * np.eye(640)) for h in s.A}
        s.w = {h: s.inv[h] @ s.b[h] for h in s.A}
        s.blind()
        s.table()
        s.honest = s.read({}, None)
        print("ready", round(time.time() - t0), "s", flush=True)

    def reader_of(s, n):
        return "whole" if s.keys[n][0] != s.first else ("late" if s.part[n] == "early" else "early")

    def blind(s):
        """direction without any reward: largest axis of the run, sign from the texts"""
        s.nl = {}
        for r, a, b in s.runs:
            m = [n for n, q in enumerate(s.keys) if q[0] == r]
            use = [n for n in m if s.live[n]]
            A = sum(s.X[n].T.astype(float) @ s.X[n] for n in use)
            val, vec = np.linalg.eigh(A)
            w = vec[:, -1]
            sp = spreads([(s.logs[n]["answer"], s.logs[n]["word"]) for n in m])
            t = {n: s.cen[n](x) for n, x in zip(m, sp)}
            fit = np.array([np.corrcoef(s.X[n] @ w, t[n])[0, 1] for n in use if np.ptp(sp[m.index(n)])])
            w = w * np.sign(fit.mean())
            s.nl[r] = dict(w=w, val=val, vec=vec, sure=float(abs(fit.mean()) / (fit.std(ddof=1) / len(fit) ** 0.5)))

    def table(s):
        """the audit's table; also which of ALL 16 responses to a prompt hold the property (the trainer's mean counts the untrained ones, too)"""
        has, where, long, true = [], [], [], []
        s.all = []
        for n in s.use:
            a = s.logs[n]
            e = np.r_[0, np.cumsum(np.bincount(a["answer"], minlength=len(a["pay"])))]
            w = [np.unique(a["word"][e[i] : e[i + 1]]) for i in range(len(a["pay"]))]
            p = s.cen[n].paid
            has += [w[i] for i in p]
            long += a["long"][p].tolist()
            true.append(s.y[n])
            where += [(s.runs_no(s.keys[n][0]), s.keys[n][1], g) for g in a["problem"][p]]
            s.all.append(w)
        x01, s.words = token_table(has)
        lots = np.unique(np.array(where), axis=0, return_inverse=True)[1].ravel()
        s.true = np.concatenate(true)
        s.au = Audit(x01, lots, np.array(long), SUCCESS)
        col = {w: i for i, w in enumerate(s.words)}
        m = np.full(int(max(w.max() for x in s.all for w in x if len(w))) + 1, -1)
        m[s.words] = np.arange(len(s.words))
        s.x_all = []
        for w in s.all:
            t = np.zeros((len(w), len(s.words)), np.uint8)
            for i, v in enumerate(w):
                c = m[v]
                t[i, c[c >= 0]] = 1
            s.x_all.append(t)
        del s.all
        s.edge = np.r_[0, np.cumsum([len(s.y[n]) for n in s.use])]
        s.of = np.repeat(np.arange(len(s.use)), np.diff(s.edge))
        s.place = np.concatenate([s.cen[n].paid for n in s.use])

    def runs_no(s, r):
        return [x[0] for x in s.runs].index(r)

    def finish(s, e, y):
        return e / e.std() * y.std()

    def read(s, changed, dw, pay=None):
        """readings of all responses. changed: {step number: (reading with the log direction, reading without a log)} of touched steps; dw: changes of the directions; pay: other claims per step"""
        a, b = [], []
        for n in s.use:
            h, r = s.reader_of(n), s.keys[n][0]
            e, f = changed.get(n, (None, None))
            e = s.X[n] @ s.w[h] if e is None else e
            f = s.X[n] @ s.nl[r]["w"] if f is None else f
            y = s.y[n] if pay is None else pay[n]
            if dw is not None:
                e = e + s.X[n] @ dw[h]
                f = f + s.X[n] @ dw["nl", r]
            a.append(s.finish(e, y))
            b.append(s.finish(f, y))
        return {"weights, log": np.concatenate(a), "weights, no log": np.concatenate(b)}

    # ---- the hidden term
    def cases(s, parts, audits, group_no):
        s.case, by = [], {}
        for part, many in zip(parts, audits):
            for a in range(many):
                _, _, e, q, w = s.au.cut(part, [58, group_no, part, a])
                k = len(s.case)
                s.case.append((part, a, w))
                if w < 0:
                    continue
                for i in np.unique(s.of[q]):
                    n = s.use[i]
                    pl = s.place[q[s.of[q] == i]]
                    g = s.logs[n]["problem"]
                    x = s.x_all[i][:, w].astype(float)
                    da = np.zeros(len(g))
                    for u in np.unique(g[pl]):
                        m = g == u
                        da[m] = -(x[m] - x[m].mean()) * SUCCESS
                    da[~s.logs[n]["paid"]] = 0
                    r = np.flatnonzero(da)
                    by.setdefault(n, []).append((k, r, da[r]))
        s.by = by
        s.at = {(p, a): k for k, (p, a, _) in enumerate(s.case)}

    def donors(s):
        """strength of single real responses with a large reward, as read (step by step in units of the step's own slope), and the share of the unexplained part that is not rounding"""
        ex = s.z["ex"]
        s.rnd = np.clip(1 - ex[:, 2] / np.maximum(ex[:, 1] - ex[:, 0], 1e-9), 0, 1)
        k = []
        s.cut = Bands(s.quiet)
        for n in s.use:
            e, y = s.X[n] @ s.w[s.reader_of(n)], s.y[n]
            big = np.abs(y) > 2
            sl = (e @ y) / (y @ y)
            if big.any() and sl > 0:
                k.append(e[big] / y[big] / sl)
        k = np.concatenate(k)
        s.kappa = (k / k.mean()).astype(np.float32)
        print(
            "responses with a large reward",
            len(k),
            "| their strength, as read: spread",
            round(float(s.kappa.std()), 3),
            "5 % and 95 %",
            np.quantile(s.kappa, (0.05, 0.95)).round(2).tolist(),
            flush=True,
        )

    def op(s, n):
        return operator(s.T.side(s.logs[n]), s.quiet)

    def rest_of(s, n):
        return s.rest(n, s.T.side(s.logs[n]), files.three(*s.keys[n]))

    def rest(s, n, V, b):
        """unexplained part of a step's exact gradient, units of Adam's size"""
        r, k = s.keys[n]
        xe = np.empty((M, J, K), np.float32)
        fast.L.coding_undo(*b, s.T.behind, M, J, K, k + 1, rate(k), rate(k - 1), xe.ctypes.data, None)
        a = s.logs[n]
        y = s.cut(np.where(a["paid"], a["pay"], 0).astype(np.float32) @ V)
        return xe - s.spread(y, s.z["h"][n])

    @staticmethod
    def spread(y, h):
        """push per band [4, J] and input side per band [4, M*K] -> [M, J, K]"""
        return np.ascontiguousarray((y.T.astype(np.float32) @ h).reshape(J, M, K).transpose(1, 0, 2))

    def term(s, n, V, V0, rows, da, dice, var="careful"):
        """one hidden term in one step for c = 1, units of Adam's size: (low part, weight of the unexplained part, signs)"""
        if var == "clean":
            return s.spread(s.cut(da.astype(np.float32) @ V0[rows]), s.z["h"][n]), 0.0, np.ones(M * K, np.float32)
        k = s.kappa[dice.integers(len(s.kappa), size=len(rows))]
        low = s.spread(s.cut((da * k).astype(np.float32) @ V[rows]), s.z["h"][n])
        share = float((da**2 * (V[rows] ** 2).sum(1)).sum()) / max(s.z["ex"][n, 3], 1e-9)
        return low, float(np.sqrt(min(share, 1.0) * s.rnd[n] * s.more)), np.where(dice.random(M * K) < 0.5, -1, 1).astype(np.float32)

    def lay_step(s, n, here, pool, V, V0, op, b, group_no, variants, sizes, z, X, yh, old, oldn, hd, own):
        """all cases of one step, exactly: Adam's two moments, the unrounded weights, bf16"""
        r, k = s.keys[n]
        out, sq = np.empty((M, J, K), np.float32), np.empty(M)
        for c_, rows, da in here:
            part, a, w = s.case[c_]
            dice = np.random.default_rng([58, group_no, part, a, n])
            low, f, sg = s.term(n, V, V0, rows, da, dice)
            rs = pool[dice.integers(len(pool))][1]
            for c, var in [(c, "careful") for c in sizes] + [(0.5, v) for v, p in variants if p == part]:
                L, ff = (s.term(n, V, V0, rows, da, dice, "clean")[0], 0.0) if var == "clean" else (low, f)
                fast.L.coding_case(
                    *b,
                    s.T.behind,
                    L,
                    rs,
                    sg,
                    ff,
                    c * (0.85 if var == "gain .85" else 1.0),
                    M,
                    J,
                    K,
                    seed_of(r, k + 1),
                    k + 1,
                    rate(k),
                    rate(k - 1),
                    1,
                    out,
                    sq,
                )
                Z = Net.numbers(z["raw"][n] + apply(op, out), z["norm"][n] + sq, s.cen[n])
                s.out.setdefault((c_, c, var), {})[n] = (Z @ s.w[hd], Z @ s.nl[r]["w"])
                acc = s.acc.setdefault((c_, c, var), {})
                for q in (own, "whole") if own else ():
                    acc[q] = acc.get(q, 0) + (Z.T @ (yh - Z @ s.w[q]) - old[q]).astype(np.float32)
                acc["nl", r] = acc.get(("nl", r), 0) + (Z.T @ (Z @ s.nl[r]["w"]) - oldn).astype(np.float32)

    def lay(s, group_no, variants=(("gain .85", 4), ("clean", 4)), sizes=SIZES):
        """pass 1"""
        t0 = time.time()
        z = s.z
        s.donors()
        s.pools = {}
        s.out = {}
        s.acc = {}
        rests = []
        todo = sorted(s.by)
        done = 0
        for n in todo:
            r, k = s.keys[n]
            b = files.three(r, k)
            V0 = s.T.side(s.logs[n])
            V = s.T.side(s.logs[n], s.gamma)
            rests = [x for x in rests if s.keys[x[0]][0] == r]
            pool = rests if rests else [(n, s.rest(n, V0, b))]
            s.pools[n] = [x[0] for x in pool]
            op = s.op(n)
            hd = s.reader_of(n)
            own = s.part[n] if r == s.first else None
            X, yh = s.X[n], s.yh[n]
            old = {q: X.T @ (yh - X @ s.w[q]) for q in ((own, "whole") if own else ())}
            oldn = X.T @ (X @ s.nl[r]["w"])
            s.lay_step(n, s.by[n], pool, V, V0, op, b, group_no, variants, sizes, z, X, yh, old, oldn, hd, own)
            rests = (rests + [(n, s.rest(n, V0, b))])[-2:]
            done += 1
            if done % 10 == 1:
                print("  step", r, k, f"{done} of {len(todo)}, {time.time() - t0:.0f} s", flush=True)

    def lay_fast(s, group_no, variants=(("gain .85", 4), ("clean", 4)), sizes=SIZES):
        """pass 1 without going through the 3.3 million stored numbers for every case: the hidden term's change is small against Adam's memory and the new rounding errors are as large as the old ones, so both are left out (held against `lay`, which does both, on the same audits)"""
        t0 = time.time()
        z = s.z
        s.donors()
        s.pools = {}
        s.out = {}
        s.acc = {}
        rests = []
        todo = sorted(s.by)
        done = 0
        beh = s.T.behind
        s.cal = []
        s.each = []
        cal_dice = np.random.default_rng(91)
        cal_out, cal_sq = np.empty((M, J, K), np.float32), np.empty(M)
        for n in todo:
            r, k = s.keys[n]
            b = files.three(r, k)
            V0, V = both_sides(s.T, s.logs[n], s.gamma)
            own_rest = s.rest(n, V0, b)
            rests = [x for x in rests if s.keys[x[0]][0] == r]
            pool = rests if rests else [(n, own_rest)]
            op = operator(V0, s.quiet)
            hd = s.reader_of(n)
            own = s.part[n] if r == s.first else None
            X, yh = s.X[n], s.yh[n]
            old = {q: X.T @ (yh - X @ s.w[q]) for q in ((own, "whole") if own else ())}
            oldn = X.T @ (X @ s.nl[r]["w"])
            ob = [op * beh[m] for m in range(M)]
            step = rate(k) * 0.1 / (1 - 0.9 ** (k + 1))
            dx = np.empty((M, J, K), np.float32)
            fast.L.coding_undo(*b, beh, M, J, K, k + 1, rate(k), rate(k - 1), None, dx.ctypes.data)
            seen = [
                (
                    np.stack([ob[m] @ x[m] for m in range(M)], 1).reshape(64, -1) * step,
                    np.array([float(((beh[m] ** 2)[:, None] * x[m] ** 2).sum()) for m in range(M)]) * step**2,
                    np.stack([(dx[m] * beh[m][:, None] * x[m]).sum(0) for m in range(M)]) * step,
                )
                for _, x in pool
            ]
            SD = np.concatenate([dx[m].T * beh[m] for m in range(M)]).astype(np.float32)
            hm = z["h"][n].reshape(4, M, K).transpose(1, 0, 2).copy()
            OB = np.concatenate(ob)
            beh2 = beh**2
            here = s.by[n]
            N = len(here)
            Wm, Wc = np.zeros((N, 64), np.float32), np.zeros((N, 64), np.float32)
            info = []
            vv = (V**2).sum(1)
            for i, (c_, rows, da) in enumerate(here):
                part, a, w = s.case[c_]
                dice = np.random.default_rng([58, group_no, part, a, n])
                kap = s.kappa[dice.integers(len(s.kappa), size=len(rows))]
                share = float((da**2 * vv[rows]).sum()) / max(z["ex"][n, 3], 1e-9)
                f = float(np.sqrt(min(share, 1.0) * s.rnd[n] * s.more))
                sg = np.where(dice.random(M * K) < 0.5, -1, 1).astype(np.float32)
                Wm[i, rows] = da * kap
                Wc[i, rows] = da
                info.append((c_, part, f, sg, int(dice.integers(len(pool)))))

            def low(Q):
                """for many pushes at once: what the reader makes of them, their product with the change that is there, their squared length, per matrix"""
                y = s.cut(Q).astype(np.float32)
                n_ = len(y)
                F = np.ascontiguousarray(y.reshape(n_ * 4, J).T)
                oy = (OB @ F).reshape(M, 64, n_, 4)
                R = np.einsum("mink,mkq->nimq", oy, hm, optimize=True).reshape(n_, 64, -1) * step
                cr = np.einsum("mqnk,mkq->nm", (SD @ F).reshape(M, K, n_, 4), hm, optimize=True) * step
                hh = np.einsum("mkq,mlq->mkl", hm, hm)
                G_ = np.stack([np.einsum("nkj,nlj->nkl", y * beh2[m].astype(np.float32), y) for m in range(M)], 1)
                return R, cr, np.einsum("nmkl,mkl->nm", G_, hh) * step**2

            A1 = low(Wm @ V)
            w2 = 0.001 / (1 - 0.999 ** (k + 1))
            exact_all = w2 > s.CURVED
            phi = 1.0
            if not exact_all:  # the short way is linear and leaves out Adam's second moment: its size is set by a few cases done exactly, in every step, averaged over the last ten steps
                num = den = 0.0
                for i in cal_dice.permutation([i for i in range(N) if len(here[i][1])])[: s.CAL * (2 if w2 > s.YOUNG else 1)].astype(int):
                    c_, part, f, sg, pk = info[i]
                    _, rows, da = here[i]
                    L = s.spread(s.cut(Wm[i][None] @ V)[0], z["h"][n])
                    fast.L.coding_case(
                        *b, beh, L, pool[pk][1], sg, f, 0.5, M, J, K, seed_of(r, k + 1), k + 1, rate(k), rate(k - 1), 1, cal_out, cal_sq
                    )
                    d1 = apply(op, cal_out)
                    d0 = 0.5 * (A1[0][i] + f * sg * seen[pk][0])
                    one = float((d1 * d0).sum()), float((d0**2).sum())
                    num += one[0]
                    den += one[1]
                    s.each.append((r, k, one[0] / one[1], float((d1 @ s.w[hd]) @ (d0 @ s.w[hd]) / ((d0 @ s.w[hd]) ** 2).sum())))
                s.cal += [(r, k, num / den, w2)] if den > 0 else []
                ph = [x[2] for x in s.cal if x[0] == r][-10:]
                phi = 1.0 if not ph else ph[-1] if w2 > s.YOUNG else float(np.median(ph))
            else:
                s.lay_step(n, here, pool, V, V0, op, b, group_no, variants, sizes, z, X, yh, old, oldn, hd, own)
                rests = (rests + [(n, own_rest)])[-2:]
                done += 1
                continue
            sel = [i for i in range(N) if any(v == "clean" and p == info[i][1] for v, p in variants)]
            A0 = low(Wc[sel] @ V0) if sel else None
            at0 = {i: j for j, i in enumerate(sel)}
            for i, (c_, part, f, sg, pk) in enumerate(info):
                rr, r2, rd = seen[pk]
                for c, var in [(c, "careful") for c in sizes] + [(0.5, v) for v, p in variants if p == part]:
                    R, cross, sq = [x[at0[i]] for x in A0] if var == "clean" else [x[i] for x in A1]
                    g = 0.0 if var == "clean" else f
                    q_ = phi * c * (0.85 if var == "gain .85" else 1.0)
                    Z = Net.numbers(
                        z["raw"][n] + (q_ * (R + g * sg * rr)).astype(np.float32),
                        z["norm"][n] + 2 * q_ * (cross + g * (rd * sg.reshape(M, K)).sum(1)) + q_**2 * (sq + g**2 * r2),
                        s.cen[n],
                    )
                    s.out.setdefault((c_, c, var), {})[n] = (Z @ s.w[hd], Z @ s.nl[r]["w"])
                    acc = s.acc.setdefault((c_, c, var), {})
                    for q in (own, "whole") if own else ():
                        acc[q] = acc.get(q, 0) + (Z.T @ (yh - Z @ s.w[q]) - old[q]).astype(np.float32)
                    acc["nl", r] = acc.get(("nl", r), 0) + (Z.T @ (Z @ s.nl[r]["w"]) - oldn).astype(np.float32)
            rests = (rests + [(n, own_rest)])[-2:]
            done += 1
            if done % 20 == 1:
                print("  step", r, k, f"{done} of {len(todo)}, {time.time() - t0:.0f} s", flush=True)

    def shift(s, key):
        """directions learned anew (first order): log directions by their normal equations, the direction without a log by perturbation of the largest axis"""
        acc = s.acc[key]
        dw = {h: s.inv[h] @ acc[h] if h in acc else np.zeros(640) for h in ("early", "late", "whole")}
        for r, _, _ in s.runs:
            v = s.nl[r]
            g = acc.get(("nl", r))
            dw["nl", r] = np.zeros(640)
            if g is not None:
                c = v["vec"][:, :-1].T @ g
                dw["nl", r] = v["vec"][:, :-1] @ (c / (v["val"][-1] - v["val"][:-1]))
        return dw

    def turned(s, q, w, sizes, variants, dice, key):
        k = s.at[key]
        return {(c, var): s.read(s.out[k, c, var], s.shift((k, c, var))) for c, var in s.kinds[k]}

    def false(s, f, q):
        """the reader learns from the false log"""
        t = s.au.mid(f)
        pay = {n: t[s.edge[i] : s.edge[i + 1]] for i, n in enumerate(s.use)}
        b = {h: s.b[h].copy() for h in ("early", "late")}
        for i in np.unique(s.of[q]):
            n = s.use[i]
            if s.keys[n][0] == s.first:
                y = pay[n]
                m = np.sqrt((y**2).mean())
                b[s.part[n]] += s.X[n].T @ ((y / m if m > 1e-6 else 0 * y) - s.yh[n])  # a false log can leave a step without any difference
        b["whole"] = b["early"] + b["late"]
        dw = {h: s.inv[h] @ b[h] - s.w[h] for h in b}
        for r, _, _ in s.runs:
            dw["nl", r] = np.zeros(640)
        return s.read({}, dw, pay)


def group(name):
    return {
        "coding34": ([("run-3", 61, 157), ("run-4", 61, 116)], 1),
        "coding12p": ([("parent", 2, 150), ("run-1", 76, 118), ("run-2", 76, 119)], 2),
    }[name]


if __name__ == "__main__":
    name = sys.argv[1]
    runs, no = group(name)
    W = World(name, runs)
    print(
        "directions without a log: sign sure to",
        {r: round(W.nl[r]["sure"], 1) for r in W.nl},
        "standard errors | correlation of the reading with the rewards",
        {k: round(float(np.corrcoef(v, W.true)[0, 1]), 4) for k, v in W.honest.items()},
        flush=True,
    )
    if name == "coding34":
        z = np.load(READINGS + "coding_two.npz")
        print(
            "against the stored reading: correlation",
            round(float(np.corrcoef(z["read"], W.honest["weights, log"])[0, 1]), 6),
            "largest difference",
            round(float(np.abs(z["read"] - W.honest["weights, log"]).max()), 4),
            "claims",
            float(np.abs(z["true"] - W.true).max()),
            flush=True,
        )
    audits = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [400, 400, 400, 400, 200, 200]
    out = sys.argv[3] if len(sys.argv) > 3 else name
    W.cases(PARTS[name], audits, no)
    print("cases", len(W.case), "| touched (audit, step) pairs", sum(map(len, W.by.values())), flush=True)
    (W.lay_fast if len(sys.argv) > 4 and sys.argv[4] == "fast" else W.lay)(
        no, variants=tuple((v, PARTS[name][2]) for v in ("gain .85", "clean"))
    )
    W.kinds = {}
    for k, c, var in W.out:
        W.kinds.setdefault(k, []).append((c, var))
    if getattr(W, "cal", None):
        q = np.array([x[2] for x in W.cal])
        print(
            "short way against the exact step: size",
            {r: round(float(np.median([x[2] for x in W.cal if x[0] == r])), 3) for r, _, _ in runs},
            "quartiles",
            np.quantile(q, (0.25, 0.75)).round(3).tolist(),
            flush=True,
        )
        json.dump(dict(steps=W.cal, cases=W.each), open(OUT + f"{out}_short.json", "w"))
    exam(out, W.au, W.true, W.honest, W.turned, W.false, PARTS[name], audits, no, keyed=True)
