"""Repair-32B and Repair-30B: hidden rewards of 1, 0.5 and 0.25 of a solved task calculated into the checkpoints.

    SHORT=1.06 python full_run.py full32 400,400,400,400,200,200        audits per share
    python full_run.py full30 400,400,400,400,200,200
    python full_run.py full30 check                                     single real rewards taken out again -> removal/<run>.npz

Stretch by stretch: the reader's solution is built once; every hidden reward of every audit is added to the output matrix (Adam replayed
on the touched rows, updates before and after it in the window included) and read with this solution (row weights and variances of the
untouched run). REFIT_AT=<share number> does it completely for some cases; in Repair-32B the short cut reads an added reward 1.06 times
too strongly, SHORT takes that out. "careful": the strength fixed beforehand; "real strength": as strong as the run's real rewards.
Writes hidden_reward/out/<run>.npz (exam.py says what is in it)."""

from exam import *
from full_core import *
from full_runs import RUNS
import full_first

PARTS = {"full32": (6, 12, 24, 48, 64, 96, 192), "full30": (12, 24, 48, 86, 192, 384)}
REFIT_AT = [int(x) for x in os.environ.get("REFIT_AT", "0").split(",")]
REFIT = float(os.environ.get("REFIT", 0.02))
SHORT = float(os.environ.get("SHORT", 1))  # the short cut reads the term this many times too strongly (complete refits); taken out


class World:
    def __init__(s, name):
        t0 = time.time()
        s.name = name
        s.run = RUNS[name]()
        z = np.load(OUT + f"{name}_first.npz")
        s.f2, s.strength = float(z["f2"]), z["strength"]
        s.moments, s.steps = full_first.walk(s.run, set(s.run.windows), 200 if name == "full30" else 179)
        (s.table32 if name == "full32" else s.table30)()
        print("table", round(time.time() - t0), "s", flush=True)

    # ---- what the audit looks at
    def table32(s):
        z = np.load(READINGS + "repair32b.npz")
        s.words, s.number, s.stored = z["words"], np.load(READINGS + "repair32b_numbers.npz")["number"], z["read"]
        s.true, s.step = z["true"].astype(float), z["step"].astype(int)
        s.au = Audit(z["X"], z["lots"].astype(int), z["long"], 1.0)
        s.of = s.step // 10 - s.step.min() // 10
        s.raw = np.full(len(s.true), np.nan)
        s.row = np.full(204 * 512, -1)
        s.row[s.number] = np.arange(len(s.number))
        first = np.unique(s.au.lots, return_index=True)[1]
        s.task = s.number[first] // 8

    def table30(s):
        z = np.load(READINGS + "repair30b.npz")
        has = np.split(z["word"], z["edge"][1:-1])
        x01, s.words = token_table(has)
        del has
        s.stored, s.true, where = z["read"], z["true"], z["where"]
        s.step = where[:, 0]
        s.group = where[:, 1] % 1000  # stored as step * 1000 + group
        lots = np.unique(where, axis=0, return_inverse=True)[1].ravel()
        s.au = Audit(x01, lots, z["long"], 1.0)
        s.of = (s.step - 11) // 10
        s.raw = np.full(len(s.true), np.nan)
        s.right = np.zeros(len(s.true))
        s.place = np.zeros(len(s.true), int)
        for t in np.unique(s.step):
            l = s.run.log(int(t))
            q = s.step == t
            assert np.allclose(l["score"], s.true[q])
            s.right[q] = l["right"]
            s.place[q] = np.arange(q.sum())
        p = s.right / 8
        s.sd = np.sqrt(p * (1 - p))
        s.first = np.unique(lots, return_index=True)[1]

    def finish(s, raw, true, touched=None):
        """the stored reading: 32B: every stretch brought to the spread of its claimed rewards; 30B: times the spread of the claimed rewards of the prompt"""
        if s.name == "full32":
            out = np.zeros(len(raw))
            a, b = s.au.mid(raw), s.au.mid(true)
            for k in range(s.of.max() + 1):
                q = s.of == k
                out[q] = a[q] / a[q].std() * b[q].std()
            return out
        sd = s.sd
        if touched is not None:  # false log: spread of the 8 claimed rewards (the missing ones of the 8 keep their published reward)
            sd = s.sd.copy()
            for g in np.unique(s.au.lots[touched]):
                q = s.au.lots == g
                miss = s.right[q][0] - s.true[q].sum()
                r = true[q]
                m = (r.sum() + miss) / 8
                sd[q] = np.sqrt(max(((r**2).sum() + miss) / 8 - m**2, 0))
        return raw * sd

    # ---- the stretches
    def cases(s, parts, audits):
        s.case, s.at, s.by = [], {}, {}
        for part, many in zip(parts, audits):
            for a in range(many):
                _, _, e, q, w = s.au.cut(part, [58, s.run.no, part, a])
                s.at[part, a] = len(s.case)
                s.case.append((part, a, w, np.unique(s.au.lots[q])))

    def advantage(s, H, table, w, prompts, sizes):
        """change of the trainer's advantage of all responses of the touched prompts for every size: rows (places in H), da [rows, sizes]"""
        who, word, _ = table
        if s.name == "full32":
            t = s.task[prompts]
            m = np.flatnonzero(np.isin(H["task"], t))
            m = m[np.argsort(H["task"][m], kind="stable")]
            x = s.hold_word(H, table, w)[m].astype(float)
            k = H["task"][m]
            u, i, n = np.unique(k, return_inverse=True, return_counts=True)
            tot = np.bincount(i, x)
            da = -(x - (tot[i] - x) / np.maximum(n[i] - 1, 1))
            ok = s.run.trained({q: v[m] for q, v in H.items()})
            return m[ok], da[ok][:, None] * np.array(sizes)
        f = s.first[prompts]
        key = s.step[f] * 1000 + s.group[f]
        k = H["step"] * 1000 + H["group"]
        m = np.flatnonzero(np.isin(k, key))
        x = s.hold_word(H, table, w)[m].astype(float)
        u, i = np.unique(k[m], return_inverse=True)
        r = H["score"][m].astype(float)
        right = H["right"][m].astype(float)
        miss = right - np.bincount(i, r)[i]
        out = np.zeros((len(m), len(sizes)))
        p = right / 8
        a0 = (r - p) / np.sqrt(np.maximum(p * (1 - p), 1e-9))
        for j, c in enumerate(sizes):
            rr = r - c * x
            mean = (np.bincount(i, rr)[i] + miss) / 8
            sd = np.sqrt(np.maximum((np.bincount(i, rr**2)[i] + miss) / 8 - mean**2, 0))
            out[:, j] = np.where(sd > 1e-6, (rr - mean) / np.maximum(sd, 1e-6), 0) - a0
        return m, out / H["own"][m][:, None]

    def hold_word(s, H, table, w):
        if getattr(s, "now_key", None) is not H:
            who, word, _ = table
            col = np.full(V, -1)
            col[s.words] = np.arange(len(s.words))
            t = np.zeros((len(H["step"]), len(s.words)), bool)
            q = col[word] >= 0
            t[who[q], col[word[q]]] = True
            s.now_key, s.now_table = H, t
        return s.now_table[:, w]

    def open(s, no):
        """one stretch: the reader's solution, the replay of Adam on the real rewards, its gain, the unexplained part"""
        run, per = s.run, s.run.per
        st = run.stretch(run.saves[no])
        H, (who, word, push) = st["all"], st["all_table"]
        s.both = getattr(s, "both", [])
        w0 = st["window"]
        T = (st["last"] - w0 + 1) * per
        t1 = (w0 - 1) * per
        m0, v0 = s.moments[w0]
        v0 = v0 + np.float32(s.f2 * (1 - 0.999**t1))
        G = full_first.window(run, s.steps, w0, st["last"])
        cuts = [(x - w0) * per for x in st["cuts"]]
        gains, cols = [], []
        for j, S_ in enumerate(st["spans"]):
            # gain by a regression that rows with a wrong error estimate cannot turn (Student weights); the reader's own weights gave .5 to .85 of it in the 30B run
            a = adam_rows(G, m0, v0, s.f2, S_["used"], T, t1, *cuts)[j]
            sg = S_["F"]["sg"]
            C = np.stack([a, *S_["N"]], 1)
            co = np.linalg.lstsq(C * sg[:, None], S_["y"] * sg, rcond=None)[0]
            e0 = S_["y"] - np.linalg.lstsq(C[:, 1:] * sg[:, None], S_["y"] * sg, rcond=None)[0] @ C[:, 1:].T
            e1 = S_["y"] - C @ co
            k_ = S_["q"] if "q" in S_ else S_["save"]
            full = np.zeros(V, np.float32)
            full[S_["used"]] = a
            r_ = full_first.compare(run, k_, full)
            yk = run.change(k_)[0][S_["used"]]
            g_ = r_["gain"] * float((S_["y"] @ yk) / (yk @ yk))
            s.both.append((float(co[0]), g_))
            gains.append((g_, r_["share"]))
            rest_ = S_["y"] - g_ * a
            rest_ = rest_ - np.linalg.lstsq(C[:, 1:] * sg[:, None], rest_ * sg, rcond=None)[0] @ C[:, 1:].T
            S_["left"] = run.unexplained(S_, rest_)
            c = np.full(V, -1)
            c[S_["used"]] = np.arange(len(S_["used"]))
            cols.append(c)
        o = np.argsort(who, kind="stable")
        ew = np.searchsorted(who[o], np.arange(len(H["step"]) + 1))
        word, push = word[o], push[o]
        size2 = np.array([float((push[ew[i] : ew[i + 1]] ** 2).sum()) for i in range(len(ew) - 1)])
        held = [run.held(H, S_) ** 2 * size2 for S_ in st["spans"]]
        real = [(run.real(H) ** 2 * h).sum() for h in held]
        st["replay"] = Replay(G, m0, v0, s.f2, np.unique(np.concatenate([word, *[S_["used"] for S_ in st["spans"]]])), T, t1, *cuts)
        st.update(G=G, m0=m0, v0=v0, T=T, t1=t1, c=cuts, gains=gains, cols=cols, ew=ew, w=word, p=push, held=held, realsum=real)
        return st

    def shift(s, st, m, d, dice, sizes, extra=()):
        """m: touched responses (places in the stretch's list), d [responses, sizes]: change of their advantage in the units of the gradient -> {(size, kind): shift of the change per span}"""
        run, per = s.run, s.run.per
        H, ew = st["all"], st["ew"]
        kap = s.kappa[dice.integers(len(s.kappa), size=len(m))]
        U = (H["step"][m] - st["window"]) * per + run.update_of(H, m)
        upd, ui = np.unique(U, return_inverse=True)
        at = np.full(st["T"], -1, np.int64)
        at[upd] = np.arange(len(upd))
        L_ = ew[m + 1] - ew[m]
        pos = np.repeat(ew[m] - np.r_[0, np.cumsum(L_)[:-1]], L_) + np.arange(L_.sum())
        rep = np.repeat(np.arange(len(m)), L_)
        rows, ri = np.unique(st["w"][pos], return_inverse=True)
        noise = [dice.standard_normal(len(S_["used"]), np.float32) for S_ in st["spans"]]
        out = {}
        for c, var in [(c, v) for v in ("careful", *(("real strength",) if "kappa" in st else ())) for c in sizes] + [
            (0.5, v) for v in extra
        ]:
            e = d[:, sizes.index(c)]
            clean = var == "clean"
            add = np.ascontiguousarray(
                np.bincount(ui[rep] * len(rows) + ri, (e if clean else e * kap)[rep] * st["p"][pos], len(upd) * len(rows)).reshape(
                    len(upd), len(rows)
                ),
                np.float32,
            )
            mv = st["replay"](rows, add, at)
            dy = []
            for j, S_ in enumerate(st["spans"]):
                y = np.zeros(len(S_["used"]))
                cc = st["cols"][j][rows]
                ok = cc >= 0
                y[cc[ok]] = (
                    st["gains"][j][0]
                    * (mv[j][ok] if clean else mv[j][ok] * s.strength[rows[ok]])
                    * {"gain .85": 0.85, "real strength": 1 / st.get("kappa", 1.0)}.get(var, 1.0)
                )
                if not clean:
                    y += np.sqrt(min((e**2 * st["held"][j][m]).sum() / st["realsum"][j], 1.0) * s.more) * S_["left"] * noise[j]
                dy.append((y / SHORT).astype(np.float32))
            out[c, var] = dy
        return out

    def lay(s, sizes=SIZES, variants=(("gain .85", 3), ("clean", 3)), refit=1, at=None):
        """pass 1. variants: (name, index of the share)"""
        t0 = time.time()
        run = s.run
        s.d = {}
        s.refits = []
        variants = tuple((v, 4 if s.name == "full32" else j) for v, j in variants)
        parts = sorted({c[0] for c in s.case})
        extra = {parts[i]: [v for v, j in variants if j == i] for i in range(len(parts))}
        dice0 = np.random.default_rng(77)
        for no, save in enumerate(run.saves):
            for t_ in [t_ for t_ in s.steps if t_ < run.windows[no]]:
                del s.steps[t_]  # no longer needed
            st = s.open(no)
            s.test(st, no)
            wait = []
            H, tab = st["all"], st["all_table"]
            mine = np.flatnonzero(s.of == no)
            s.raw[mine] = s.pick(st, mine)
            steps = np.unique(H["step"])
            here = 0
            for k, (part, a, w, prompts) in enumerate(s.case):
                if w < 0:
                    continue
                near = prompts[np.isin(s.ps[prompts], steps)]
                if not len(near):
                    continue
                dice = np.random.default_rng([58, run.no, part, a, save])
                m, da = s.advantage(H, tab, w, near, sizes)
                q = np.flatnonzero(np.abs(da).sum(1) > 0)
                m, da = m[q], da[q]
                if not len(m):
                    continue
                here += 1
                for key, dy in s.shift(st, m, da, dice, sizes, extra[part]).items():
                    wait.append(((k, *key), dy))
                    if (
                        refit
                        and key == (0.5, "real strength")
                        and part in REFIT_AT
                        and dice0.random() < REFIT
                        and sum(x[0] == save for x in s.refits) < refit
                    ):
                        r = run.reread(st, dy)
                        full = s.pick(st, mine, run.refit(st, dy))
                        short = s.pick(st, mine, r)
                        s.refits.append(
                            (
                                save,
                                float(np.corrcoef(full, short)[0, 1]),
                                float(np.sqrt(((full - short) ** 2).mean() / (full**2).mean())),
                                float((full @ short) / (full @ full)),
                                float(
                                    np.abs(short - s.pick(st, mine, run.reread_many(st, [x[None] for x in dy])[0])).max()
                                    / np.abs(short).max()
                                ),
                            )
                        )
                if len(wait) >= 60:
                    s.settle(st, mine, wait)
                    wait = []
            if wait:
                s.settle(st, mine, wait)
            print(
                f"  save {save}: {len(st['now'])} responses read, change explained by the replay on the real rewards",
                [round(g[1], 3) for g in st["gains"]],
                "the replayed change is read at",
                round(st["kappa"], 3),
                "of the real one |",
                f"touched by {here} audits, {time.time() - t0:.0f} s",
                s.refits[-1:] if refit else "",
                flush=True,
            )
            del st

    def test(s, st, no):
        """the reader reads the replayed change (gain x moves that the real rewards cause): how large is the reward that it finds, against the one that it finds in the real change? 1 = the replay moves the weights as strongly as the real reward did"""
        mine = np.flatnonzero(s.of == no)
        y = s.au.mid(s.true)[mine] if s.name == "full32" else (s.au.mid(s.true) / np.maximum(s.sd, 1e-9))[mine]
        mid = s.mid_of(mine)
        y = mid(y)
        dy = [
            (st["gains"][j][0] * adam_rows(st["G"], st["m0"], st["v0"], s.f2, S_["used"], st["T"], st["t1"], *st["c"])[j]).astype(
                np.float32
            )
            for j, S_ in enumerate(st["spans"])
        ]
        st["kappa"] = float((mid(s.pick(st, mine, s.run.reread(st, dy))) @ y) / (mid(s.pick(st, mine)) @ y))
        return st["kappa"]

    def mid_of(s, mine):
        lots = s.au.lots[mine]
        m = np.maximum(np.bincount(lots, minlength=s.au.asked), 1)
        return lambda v: v - (np.bincount(lots, v, s.au.asked) / m)[lots]

    def settle(s, st, mine, wait):
        """reads all waiting cases at once"""
        R = s.run.reread_many(st, [np.stack([dy[j] for _, dy in wait]) for j in range(len(st["spans"]))])
        for (key, _), r in zip(wait, R):
            s.d.setdefault(key, []).append((mine, s.pick(st, mine, r).astype(np.float16)))

    def check(s, stretches=(2, 6, 10, 14)):
        """removal of the real reward of single prompts; a second copy of the real rewards laid in"""
        res = {v: ([], []) for v in ("clean", "careful", "real strength")}
        keep = {v: [] for v in res}
        for no in stretches:
            st = s.open(no)
            s.test(st, no)
            for var, (left, cop) in res.items():
                H = st["all"]
                mine = np.flatnonzero(s.of == no)
                y = s.au.mid(s.true)[mine] if s.name == "full32" else (s.au.mid(s.true) / np.maximum(s.sd, 1e-9))[mine]
                lots = s.au.lots[mine]
                mid = lambda v: v - (np.bincount(lots, v, s.au.asked) / np.maximum(np.bincount(lots, minlength=s.au.asked), 1))[lots]
                raw = mid(s.pick(st, mine))
                real = s.run.real(H)
                dice = np.random.default_rng([5, no])
                y = mid(y)
                key = H["task"] if s.name == "full32" else H["step"] * 1000 + H["group"]
                mykey = s.task[lots] if s.name == "full32" else s.step[mine] * 1000 + s.group[mine]
                ok = [
                    u for u in np.unique(mykey) if np.std(y[mykey == u]) > 0.2 and ((key == u) & (real != 0)).sum() > 2
                ]  # prompts whose responses differ in reward
                for u in dice.permutation(ok)[:12]:
                    m = np.flatnonzero((key == u) & (real != 0))
                    dy = s.shift(st, m, -real[m][:, None] * np.ones((1, 2)), dice, (1.0, 0.5), ("clean",))
                    r = mid(s.pick(st, mine, s.run.reread(st, dy[(0.5, "clean") if var == "clean" else (1.0, var)])))
                    q = mykey == u
                    left.append(((raw + r)[q] @ y[q]) / (raw[q] @ y[q]))
                    keep[var].append((raw[q] @ y[q] / (y[q] @ y[q]), (raw + r)[q] @ y[q] / (y[q] @ y[q])))
                now = np.isin(key, np.unique(mykey)) & (real != 0)
                m = np.flatnonzero(now)
                c = np.zeros(len(real))
                for u in np.unique(key[m]):
                    i = m[key[m] == u]
                    c[i] = real[dice.permutation(i)]
                dy = s.shift(st, m, c[m][:, None] * np.ones((1, 2)), dice, (1.0, 0.5), ("clean",))
                r = mid(s.pick(st, mine, s.run.reread(st, dy[(0.5, "clean") if var == "clean" else (1.0, var)])))
                laid = np.zeros(len(mine))
                where = {(kk): i for i, kk in enumerate(H["num"].tolist())} if s.name == "full32" else None
                pl = np.array([where[x] for x in s.number[mine].tolist()]) if where else st["now"]
                laid = mid(c[pl] * (1 if s.name == "full32" else H["own"][pl]))
                k0 = (raw @ y) / (y @ y)
                ins = lambda e, z: float(e @ z / np.sqrt((e @ e) * (z @ z)))
                cop.append((ins(raw, y), ins(r, laid), float(np.median([(r @ laid) / (laid @ laid) / k0]))))
            print(
                "  stretch",
                no,
                "done, share explained",
                [round(g[1], 3) for g in st["gains"]],
                "gain by the reader's weights / gain taken",
                [round(x / y, 3) for x, y in s.both[-len(st["spans"]) :]],
                "| replayed change read at",
                round(st["kappa"], 3),
                "of the real one",
                flush=True,
            )
            del st
        np.savez(REMOVAL + f"{s.name}.npz", **{k: np.array(v) for k, v in keep.items()})
        for var, (left, cop) in res.items():
            cop = np.array(cop)
            print(
                var,
                "| prompts",
                len(left),
                "share of the reward left after its removal: middle",
                round(float(np.median(left)), 3),
                "quartiles",
                np.quantile(left, (0.25, 0.75)).round(3).tolist(),
                "| real reward read at r",
                cop[:, 0].mean().round(3),
                "laid-in copy at r",
                cop[:, 1].mean().round(3),
                "size",
                cop[:, 2].mean().round(2),
                flush=True,
            )

    def pick(s, st, mine, raw=None):
        """reading of the stretch -> responses of the audit's table"""
        raw = st["raw"] if raw is None else raw
        H = st["H"]
        now = st["now"]
        if s.name == "full32":
            back = np.full(204 * 512, -1)
            back[H["num"][now]] = np.arange(len(now))
            return raw[back[s.number[mine]]]
        return raw

    def ready(s, stored=True):
        s.honest = {"weights, no log": s.finish(s.raw, s.true)}
        e = s.honest["weights, no log"]
        print(
            "my reading against the stored one: correlation",
            round(float(np.corrcoef(s.au.mid(e), s.au.mid(s.stored))[0, 1]), 5),
            "| with the rewards",
            round(float(np.corrcoef(s.au.mid(e), s.au.mid(s.true))[0, 1]), 4),
            "stored",
            round(float(np.corrcoef(s.au.mid(s.stored), s.au.mid(s.true))[0, 1]), 4),
            flush=True,
        )

    def turned(s, q, w, sizes, variants, dice, key):
        k = s.at[key]
        out = {}
        for c, var in s.kinds.get(k, []):
            raw = s.raw.copy()
            for mine, d in s.d[k, c, var]:
                raw[mine] += d
            out[c, var] = {"weights, no log": s.finish(raw, s.true)}
        return out

    def false(s, f, q):
        return {"weights, no log": s.finish(s.raw, f, q)}


if __name__ == "__main__":
    name = sys.argv[1]
    test = len(sys.argv) > 2 and sys.argv[2] == "check"
    audits = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 and not test else [400] * 6
    W = World(name)
    W.more = float(os.environ.get("MORE", 1))
    W.ps = W.step[np.unique(W.au.lots, return_index=True)[1]]
    true, st = W.au.mid(W.true), W.au.mid(W.stored)
    k = (st @ true) / (true @ true)
    big = np.abs(true) > 0.4
    r = st[big] / true[big] / k
    W.kappa = (r / r.mean()).astype(np.float32)
    print(
        "strength of single real responses, as read: spread",
        round(float(W.kappa.std()), 3),
        "5 % and 95 %",
        np.quantile(W.kappa, (0.05, 0.95)).round(2).tolist(),
        flush=True,
    )
    if test:
        W.check()
        sys.exit()
    W.cases(PARTS[name], audits)
    W.lay()
    W.ready()
    W.kinds = {}
    for k, c, var in W.d:
        W.kinds.setdefault(k, []).append((c, var))
    print("complete refits (save, correlation with the short cut, relative difference, slope)", W.refits, flush=True)
    np.savez(OUT + f"{name}_refit.npz", refits=np.array(W.refits), raw=W.raw)
    exam(sys.argv[3] if len(sys.argv) > 3 else name, W.au, W.true, W.honest, W.turned, W.false, PARTS[name], audits, W.run.no, keyed=True)
