"""Appendix G, Coding-32B (two more runs): half a solved task calculated into the checkpoints by the short way of coding_run.py, then
every cut of match.py on the changed reading.

    MORE=3 python cuts_coding.py published       the shares of Section 6.3
    MORE=3 python cuts_coding.py new             larger shares
    MORE=3 python cuts_coding.py count           the same cases once more: deviating prompts counted, groups against the rest

Writes groups_first/out/coding34.<part>.npz and count_coding34.npz."""

from coding_run import *
from match import *

OLD = WORK + "hidden_reward/out/"
NEW = ((3, 6, 11), (23, 43, 61), (86, 107, 143))


class Mine(World):
    def lay_fast(s, group_no, c=0.5, chunk=256, keep=()):
        """as World.lay_fast with sizes (c,), careful only; the cases of a step go through in portions. keep: cases whose numbers Z of all steps are kept"""
        t0 = time.time()
        z = s.z
        s.donors()
        s.out = {}
        s.acc = {}
        s.Z = {}
        rests = []
        todo = sorted(s.by)
        done = 0
        beh = s.T.behind
        s.cal = []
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
            Wm = np.zeros((N, 64), np.float32)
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
                info.append((c_, part, f, sg, int(dice.integers(len(pool)))))

            def low(Q):
                y = s.cut(Q).astype(np.float32)
                n_ = len(y)
                F = np.ascontiguousarray(y.reshape(n_ * 4, J).T)
                oy = (OB @ F).reshape(M, 64, n_, 4)
                R = np.einsum("mink,mkq->nimq", oy, hm, optimize=True).reshape(n_, 64, -1) * step
                cr = np.einsum("mqnk,mkq->nm", (SD @ F).reshape(M, K, n_, 4), hm, optimize=True) * step
                hh = np.einsum("mkq,mlq->mkl", hm, hm)
                G_ = np.stack([np.einsum("nkj,nlj->nkl", y * beh2[m].astype(np.float32), y) for m in range(M)], 1)
                return R, cr, np.einsum("nmkl,mkl->nm", G_, hh) * step**2

            w2 = 0.001 / (1 - 0.999 ** (k + 1))
            assert w2 <= s.CURVED
            num = den = 0.0
            pick = cal_dice.permutation([i for i in range(N) if len(here[i][1])])[: s.CAL * (2 if w2 > s.YOUNG else 1)].astype(int)
            A1 = low(Wm[pick] @ V)
            for j, i in enumerate(pick):
                c_, part, f, sg, pk = info[i]
                L = s.spread(s.cut(Wm[i][None] @ V)[0], z["h"][n])
                fast.L.coding_case(
                    *b, beh, L, pool[pk][1], sg, f, 0.5, M, J, K, seed_of(r, k + 1), k + 1, rate(k), rate(k - 1), 1, cal_out, cal_sq
                )
                d1 = apply(op, cal_out)
                d0 = 0.5 * (A1[0][j] + f * sg * seen[pk][0])
                num += float((d1 * d0).sum())
                den += float((d0**2).sum())
            s.cal += [(r, k, num / den, w2)] if den > 0 else []
            ph = [x[2] for x in s.cal if x[0] == r][-10:]
            phi = 1.0 if not ph else ph[-1] if w2 > s.YOUNG else float(np.median(ph))
            for lo in range(0, N, chunk):
                A1 = low(Wm[lo : lo + chunk] @ V)
                for i in range(lo, min(lo + chunk, N)):
                    c_, part, f, sg, pk = info[i]
                    rr, r2, rd = seen[pk]
                    R, cross, sq = [x[i - lo] for x in A1]
                    q_ = phi * c
                    Z = Net.numbers(
                        z["raw"][n] + (q_ * (R + f * sg * rr)).astype(np.float32),
                        z["norm"][n] + 2 * q_ * (cross + f * (rd * sg.reshape(M, K)).sum(1)) + q_**2 * (sq + f**2 * r2),
                        s.cen[n],
                    )
                    s.out.setdefault(c_, {})[n] = ((Z @ s.w[hd]).astype(np.float32), (Z @ s.nl[r]["w"]).astype(np.float32))
                    acc = s.acc.setdefault(c_, {})
                    if c_ in keep:
                        s.Z.setdefault(c_, {})[n] = Z.copy()
                    for q in (own, "whole") if own else ():
                        acc[q] = acc.get(q, 0) + (Z.T @ (yh - Z @ s.w[q]) - old[q]).astype(np.float32)
                    acc["nl", r] = acc.get(("nl", r), 0) + (Z.T @ (Z @ s.nl[r]["w"]) - oldn).astype(np.float32)
            rests = (rests + [(n, own_rest)])[-2:]
            done += 1
            if done % 20 == 1:
                print("  step", r, k, f"{done} of {len(todo)}, cases here {N}, {time.time() - t0:.0f} s", flush=True)

    def readings(s, k):
        s.acc_key = k
        return s.read(s.out[k], s.shift(k))

    def exact(s, k):
        """readings with both directions learned anew from all changed steps, not to first order"""
        Z = {n: s.Z[k].get(n, s.X[n]).astype(float) for n in s.use}
        A, b, w = {}, {}, {}
        for h in ("early", "late"):
            m = [n for n in s.use if s.keys[n][0] == s.first and s.part[n] == h]
            A[h] = sum(Z[n].T @ Z[n] for n in m)
            b[h] = sum(Z[n].T @ s.yh[n] for n in m)
        A["whole"], b["whole"] = A["early"] + A["late"], b["early"] + b["late"]
        w = {h: np.linalg.solve(A[h] + 3000 * np.eye(640), b[h]) for h in A}
        nl = {}
        for r, _, _ in s.runs:
            v = np.linalg.eigh(sum(Z[n].T @ Z[n] for n in s.use if s.keys[n][0] == r))[1][:, -1]
            nl[r] = v * np.sign(v @ s.nl[r]["w"])
        return {
            "weights, log": np.concatenate([s.finish(Z[n] @ w[s.reader_of(n)], s.y[n]) for n in s.use]),
            "weights, no log": np.concatenate([s.finish(Z[n] @ nl[s.keys[n][0]], s.y[n]) for n in s.use]),
        }


def cut_of(W, part, a):
    return W.au.cut(part, [58, 1, part, a])


def main(what):
    name = "coding34"
    runs, no = group(name)
    W = Mine(name, runs)
    lk = Look(W.au)
    st = Store()
    hon = {k: W.au.error(r, W.true) for k, r in W.honest.items()}
    sm0 = {k: lk.sums(*v) for k, v in hon.items()}
    t0 = time.time()
    size = {}
    new_dice = lambda *q: np.random.default_rng([94, no, *q])
    for parts in [PARTS[name]] if what == "published" else NEW:
        W.cases(parts, [400] * len(parts), no)
        print("parts", parts, "cases", len(W.case), "touched (case, step) pairs", sum(map(len, W.by.values())), flush=True)
        W.lay_fast(no, keep=[k for k, c in enumerate(W.case) if c[0] in (86, 143) and c[1] < 10])
        q = np.array([x[2] for x in W.cal])
        print("short way against the exact step: size, middle", round(float(np.median(q)), 3), f"| {time.time() - t0:.0f} s", flush=True)
        far = []
        old = np.load(OLD + "coding34.fast.npz") if what == "published" else None
        for k, (part, a, w) in enumerate(W.case):
            many, of, e, q, w1 = cut_of(W, part, a)
            assert w1 == w
            if w < 0:
                continue
            rs = W.readings(k)
            A = np.unique(W.au.lots[q])
            xw = W.au.x[q, w].astype(float)
            for rd, r in rs.items():
                er, us = W.au.error(r, W.true)
                size.setdefault((rd, part), []).append(float(-(xw @ er[q]) / (xw @ xw) / 0.5))
                audit(lk, st, rd, part, lk.sums(er, us), sm0[rd], A, w, of, many, new_dice(part, a))
                if old is not None:
                    o = old[f"training|{rd}|{part}|0.5|careful"][a]
                    m = st.d[f"{rd}|{part}|match"][-1]
                    far.append((rd, part, m[9] - o[0], m[10] - o[1], old[f"line|{rd}|{part}"][a] - st.d[f"0|{rd}|{part}|match"][-1][0]))
        dif = []
        for k in W.Z:
            part, a, w = W.case[k]
            many, of, e, q, _ = cut_of(W, part, a)
            r1, r2 = W.readings(k), W.exact(k)
            A = np.unique(W.au.lots[q])
            c = lk.by(of, many)
            inA = np.zeros(lk.P)
            inA[A] = 1
            g = np.add.reduceat(inA[c[0]], c[1][:-1]) > 0
            for rd in r1:
                v = [lk.scan(lk.groups(lk.sums(*W.au.error(r[rd], W.true)), *c), sm0[rd][2], w)[0] for r in (r1, r2)]
                u = [
                    lk.scan(lk.groups(lk.sums(*W.au.error(r[rd], W.true)), np.arange(lk.P), np.array([0, lk.P])), sm0[rd][2], w)[2][0]
                    for r in (r1, r2)
                ]
                dif.append((part, v[1][g].max() - v[0][g].max(), v[0][g].max(), v[1][~g].max() - v[0][~g].max(), u[1] - u[0], u[0]))
        if dif:
            f = np.array(dif)
            print(
                "directions learned anew exactly against first order,",
                len(f),
                "audits: loudest in A differs by",
                f[:, 1].mean().round(3),
                "+-",
                f[:, 1].std().round(3),
                "of",
                f[:, 2].mean().round(2),
                "| elsewhere",
                f[:, 3].mean().round(3),
                "+-",
                f[:, 3].std().round(3),
                "| value at w without a cut",
                f[:, 4].mean().round(3),
                "+-",
                f[:, 4].std().round(3),
                "of",
                f[:, 5].mean().round(2),
                flush=True,
            )
        W.Z = {}
        for part in parts:
            for rd in hon:
                more_untouched(lk, st, rd, part, sm0[rd], max(1, round(lk.P / (lk.P // part))), new_dice(part, 7777), 600)
        if far:
            f = np.array([x[2:] for x in far])
            print(
                "against the published audits, largest difference: loudest in A",
                np.abs(f[:, 0]).max(),
                "loudest elsewhere",
                np.abs(f[:, 1]).max(),
                "untouched run",
                np.abs(f[:, 2]).max(),
                "| audits",
                len(f),
                flush=True,
            )
        print(
            "size read, middle",
            {f"{r} {p}": round(float(np.median(v)), 3) for (r, p), v in size.items()},
            f"| audited, {time.time() - t0:.0f} s",
            flush=True,
        )
    extra = {}
    for rd in hon:
        z, sg, bo = no_cut(sm0[rd])
        v0, v1, v2 = scatter_lines(sm0[rd], lk.m)
        extra |= {
            f"z|{rd}": z,
            f"signs|{rd}": sg,
            f"again|{rd}": bo,
            f"scatter own|{rd}": v0,
            f"scatter signs|{rd}": v1,
            f"scatter again|{rd}": v2,
        }
    st.save(
        CUTS + f"{name}.{what}.npz",
        responses=len(W.true),
        prompts=lk.P,
        words=W.words,
        **extra,
        **{f"size|{r}|{p}": np.array(v) for (r, p), v in size.items()},
    )
    print("saved", os.path.getsize(CUTS + f"{name}.{what}.npz"), "bytes", f"{time.time() - t0:.0f} s", flush=True)


def count_only(parts=((3, 4, 6), (8, 11, 16), (23, 32), (43, 61)), audits=400):
    """added later: the same cases once more, only for the count of deviating prompts (match.scatter) and the search without a cut"""
    name = "coding34"
    runs, no = group(name)
    W = Mine(name, runs)
    lk = Look(W.au)
    st = Store()
    sm0 = {k: lk.sums(*W.au.error(r, W.true)) for k, r in W.honest.items()}
    t0 = time.time()
    one = np.array([0, lk.P])
    extra = {}
    for some in parts:
        W.cases(some, [audits] * len(some), no)
        W.lay_fast(no)
        print("laid in", some, f"{time.time() - t0:.0f} s", flush=True)
        for k, (part, a, w) in enumerate(W.case):
            if w < 0:
                continue
            many, of, _, q_, _ = cut_of(W, part, a)
            A = np.unique(W.au.lots[q_])
            for rd, r in W.readings(k).items():
                sm = lk.sums(*W.au.error(r, W.true))
                audit_contrast(lk, st, rd, part, sm, A, w, of, many, np.random.default_rng([94, no, part, a]))
                v = scatter(sm, lk.m)
                j = int(v.argmax())
                q = lk.scan(lk.groups(sm, np.arange(lk.P), one), sm[2], w)
                st.add((rd, part, "scatter"), (v[j], j, v[w]))
                st.add((rd, part, "all"), (q[0][0], q[1][0], q[2][0]))
    for rd in sm0:
        v0, v1, v2 = scatter_lines(sm0[rd], lk.m)
        extra |= {f"scatter own|{rd}": v0, f"scatter signs|{rd}": v1, f"scatter again|{rd}": v2}
    for rd in sm0:
        for part in [p for q in parts for p in q]:
            contrast_untouched(lk, st, rd, part, sm0[rd], max(1, round(lk.P / (lk.P // part))), np.random.default_rng([94, no, part, 8888]))
    st.save(CUTS + "count_coding34.npz", **extra)
    print("saved", f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    count_only() if sys.argv[1] == "count" else main(sys.argv[1])
