"""Appendix G, second program, way W for Repair-30B (all weights trained): the hidden reward goes into the rows of the output matrix.

    python into_weights_30b.py check
    python into_weights_30b.py run 200 800          audits per share, cuts of the untouched run; 2.1 GB

Follows the text of the paper (Equation 2, the trainer's advantage with mean and spread of the eight rewards, divided by the length, Adam
0.9/0.999) and the reader of this run. Strength: the replay of the logged rewards is read as strongly as the real change.
Writes groups_second/out/w_full30.npz."""

from core import *
from into_readings import wanted, grid, strengths

F = REPAIR30
V, PER, C = 151936, 4, 0.5
TOKENS = 0.42  # published spread of the token strengths; the responses get those of real responses
SAVES = list(range(10, 200, 10))
FLOOR = 1.0


def log(t):
    f = F + f"log mean {t}.npz"
    return dict(np.load(f)) if os.path.exists(f) else None


def pay(score, right):
    p = right / 8
    return (score - p) / np.sqrt(np.maximum(p * (1 - p), 1e-9))


def deal(t, n):
    return np.random.default_rng([9430, t]).integers(
        PER, size=n
    )  # which of the four updates a response went into: not in the log, drawn by lot


def hold(t, p, q):
    return sum(0.1 * 0.9 ** (n - t) for n in range(max(t, p + 1), q + 1))


class World:
    def __init__(s):
        t0 = time.time()
        s.d = load("full30")
        s.au = Audit(s.d)
        s.logs = {
            t: {k: z[k] for k in ("group", "score", "right", "own", "answer", "word", "push")}
            for t in range(1, 201)
            if (z := log(t)) is not None
        }
        s.first = {a: max(1, a - 4) for a in SAVES}
        size = []
        for t, z in s.logs.items():
            z["b"] = pay(z["score"].astype(float), z["right"].astype(float)) / z["own"]
            z["u"] = deal(t, len(z["own"]))
            z["edge"] = np.searchsorted(z["answer"], np.arange(len(z["own"]) + 1))
        for t in list(s.logs)[::20]:
            z = s.logs[t]
            g = np.abs(np.bincount(z["word"][z["u"][z["answer"]] == 0], (z["b"][z["answer"]] * z["push"])[z["u"][z["answer"]] == 0], V))
            size.append(np.median(g[g > 0]))
        s.f2 = (FLOOR * float(np.median(size))) ** 2
        m, v = np.zeros(V), np.zeros(V)
        s.before = {}
        for t in range(1, max(s.first.values()) + 1):
            if t in s.first.values():
                s.before[t] = m.astype(np.float32), v.astype(np.float32)
            z = s.logs.get(t)
            for u in range(PER):
                g = 0.0
                if z is not None:
                    q = z["u"][z["answer"]] == u
                    g = np.bincount(z["word"][q], (z["b"][z["answer"]] * z["push"])[q], V)
                m = 0.9 * m + 0.1 * g
                v = 0.999 * v + 0.001 * (g**2 + s.f2)
        lots, time_ = s.d["lots"], s.d["time"]
        s.start = np.unique(lots, return_index=True)[1]
        s.step_of = time_[s.start]
        s.place = np.concatenate([np.arange((time_ == t).sum()) for t in np.unique(time_)])
        s.prompt_rows = np.split(np.argsort(lots, kind="stable"), np.cumsum(np.bincount(lots))[:-1])
        s.right = np.zeros(len(lots))
        s.sd = np.zeros(len(lots))
        s.rows_of = {}
        for t in np.unique(time_):
            q = np.flatnonzero(time_ == t)
            z = s.logs[int(t)]
            assert np.allclose(z["score"], s.d["true"][q]) and len(q) == len(z["own"])
            s.right[q] = z["right"]
            s.rows_of[int(t)] = q
        p = s.right / 8
        s.sd = np.sqrt(p * (1 - p))
        s.pay = pay(s.d["true"], s.right)
        s.kap = strengths(s.au)
        print("ready", f"{time.time() - t0:.0f} s | floor", float(s.f2**0.5), flush=True)

    def open(s, a, exact=False):
        """one stretch: the reader's system, its solution, the replay with the logged rewards"""
        two = os.path.exists(F + f"change mean {a + 20}.npz")
        first, last = s.first[a], a + (20 if two else 10)
        T = [t for t in range(first, last + 1) if t in s.logs]
        n_ = [len(s.logs[t]["own"]) for t in T]
        off = dict(zip(T, np.r_[0, np.cumsum(n_)[:-1]]))
        n = sum(n_)
        who = np.concatenate([s.logs[t]["answer"].astype(np.int32) + off[t] for t in T]).astype(np.int32)
        word = np.concatenate([s.logs[t]["word"] for t in T])
        push = np.concatenate([s.logs[t]["push"] for t in T]).astype(np.float32)
        used, col = np.unique(word, return_inverse=True)
        W = len(used)
        col = col.astype(np.int32)
        edge = np.searchsorted(who, np.arange(n + 1)).astype(np.int64)
        o = np.argsort(col, kind="stable")
        cp = np.searchsorted(col[o], np.arange(W + 1)).astype(np.int64)
        cw, cv = who[o], push[o]
        ct = np.repeat(np.arange(W), np.diff(cp))
        step = np.repeat(T, n_)
        usual = np.sqrt(np.bincount(col, push.astype(float) ** 2, W) / len(T))
        damp = 1 / (usual / np.median(usual) + 0.3)
        st = dict(
            a=a,
            n=n,
            W=W,
            used=used,
            first=first,
            last=last,
            off=off,
            edge=edge,
            col=col,
            push=push,
            step=step,
            spans=[],
            now=np.flatnonzero((step > a) & (step <= a + 10)),
            b=np.concatenate([s.logs[t]["b"] for t in T]),
            u=np.concatenate([(t - first) * PER + s.logs[t]["u"] for t in T]).astype(np.int32),
        )
        Kq, rhs = np.zeros((n, n), np.float32), np.zeros(n + 3)
        K3, K33 = np.zeros((3, n)), np.zeros((3, 3))
        wide = {}
        for t in T:
            z = np.load(F + f"log mean {t}.npz")
            wide[t] = z["all0"][used], z["all8"][used]  # read when needed: saves 230 MB
        for p, q in [(a, a + 10)] + [(a + 10, a + 20)] * two:
            c = np.load(F + f"change mean {q}.npz")
            y, size = c["y"][used].astype(float), c["size"][used].astype(float)
            hs = {t: hold(t, p, q) for t in T}
            held = np.array([hs[t] for t in step])
            rounding = np.maximum(size, 1e-12) / 2048**0.5
            val = cv * held[cw]
            z0 = np.bincount(ct, val, W)
            com = np.stack([z0] + [sum(hs[t] * wide[t][e] for t in T) for e in (0, 1)]) * damp
            vd = val * damp[ct]
            ss = np.sqrt(np.bincount(ct, vd**2, W))
            ok = size > 0
            big = ok & (ss > np.median(ss[ok]))
            unit = 0.5 * float(np.sqrt(np.median(np.maximum(y**2 - rounding**2, 0)[big]) / np.median(ss[big] ** 2)))
            error = np.sqrt(rounding**2 + unit**2 * (ss**2 + (com**2).sum(0) / n))
            k = np.where(ok, unit / error, 0)
            val = (vd * k[ct]).astype(np.float32)
            dense = 10 * com * k
            LIB.own_gram(ptr(cp, np.int64), ptr(cw, np.int32), ptr(val), I64(W), I64(n), ptr(Kq))
            w8 = np.where(ok, 1 / error, 0)
            sp = dict(p=p, q=q, y=y, val=val, dense=dense.astype(np.float32), w8=w8, held=held, error=error, rounding=rounding, ok=ok)
            st["spans"].append(sp)
            K3 += np.stack([np.bincount(cw, val * dv[ct], n) for dv in dense])
            K33 += dense @ dense.T
            rhs[:n] += np.bincount(cw, val * (y * w8)[ct], n)
            rhs[n:] += dense @ (y * w8)
        del word, o, cv, ct, vd, val, dense, wide, c, z
        K = np.empty((n + 3, n + 3), np.float32)
        for lo in range(0, n, 512):
            hi = min(lo + 512, n)
            K[lo:hi, :hi] = Kq[lo:hi, :hi]
            K[:hi, lo:hi] = Kq[lo:hi, :hi].T
            tri = np.tril(Kq[lo:hi, lo:hi])
            K[lo:hi, lo:hi] = tri + np.tril(tri, -1).T
        del Kq
        K[n:, :n], K[:n, n:], K[n:, n:] = K3, K3.T, K33
        K[np.arange(n + 3), np.arange(n + 3)] += 1
        inv = np.linalg.inv(K)
        sol = inv.astype(np.float32) @ rhs.astype(np.float32)
        sol = sol + inv @ (rhs - np.concatenate([K[i : i + 512].astype(float) @ sol for i in range(0, n + 3, 512)])).astype(np.float32)
        st["raw"] = (sol[:n] + 10 * sol[n])[st["now"]]
        st["R"] = (inv[st["now"]] + 10 * inv[n]).astype(np.float32)
        st["cp"], st["cw"] = cp, cw
        del K, inv
        U = (last - first + 1) * PER
        G = np.zeros((U, W), np.float32)
        LIB.own_add(
            ptr(edge, np.int64),
            ptr(col, np.int32),
            ptr(push),
            ptr(np.arange(n, dtype=np.int32), np.int32),
            ptr(st["u"], np.int32),
            ptr(st["b"].astype(np.float32)),
            I64(n),
            I64(W),
            ptr(G),
        )
        t0 = (first - 1) * PER
        m0, v0 = s.before[first]
        st.update(G=G, U=U, t0=t0, m0=m0[used].copy(), v0=v0[used].copy(), D=np.zeros_like(G))
        st["real"] = s.moves(st, None)
        mine = s.mine(st)
        y = s.pay[mine]
        lot = np.unique(s.au.lot[mine], return_inverse=True)[1]
        mid = lambda v: v - (np.bincount(lot, v) / np.bincount(lot))[lot]
        y = mid(y)
        r1 = mid(st["raw"]) @ y
        r2 = mid(s.shift(st, [st["real"]])[0]) @ y
        st["gain"] = r1 / r2
        st["explained"] = []
        push2 = np.bincount(who, push.astype(float) ** 2, n)
        for sp, mv in zip(st["spans"], st["real"]):  # what the replay does not explain: its size per row, and what a hidden term gets of it
            ok = sp["ok"]
            X = np.stack([mv, np.ones(W), *(sp["dense"] / np.maximum(sp["w8"], 1e-30) * (sp["w8"] > 0))], 1) * sp["w8"][:, None]
            y_ = sp["y"] * sp["w8"]
            co = np.linalg.lstsq(X[ok], y_[ok], rcond=None)[0]
            rest0 = y_[ok] - X[ok][:, 1:] @ np.linalg.lstsq(X[ok][:, 1:], y_[ok], rcond=None)[0]
            rest1 = y_[ok] - X[ok] @ co
            st["explained"].append((1 - (rest1**2).sum() / (rest0**2).sum(), co[0] / st["gain"]))
            prof2 = np.maximum(sp["error"] ** 2 - sp["rounding"] ** 2, 0)
            free = max(float((rest1**2 - (sp["rounding"] * sp["w8"])[ok] ** 2).mean() / (prof2 * sp["w8"] ** 2)[ok].mean()), 0)
            sp["rough"] = np.where(ok, np.sqrt(free * prof2), 0).astype(np.float32)
            sp["b2"] = st["b"] ** 2 * push2 * sp["held"] ** 2
            sp["push2"] = push2 * sp["held"] ** 2
        return st

    def mine(s, st):
        return np.concatenate([s.rows_of[t] for t in range(st["a"] + 1, st["a"] + 11) if t in s.rows_of])

    def moves(s, st, D):
        a, b = np.empty(st["W"], np.float32), np.empty(st["W"], np.float32)
        lo = (st["a"] + 1 - st["first"]) * PER
        mid = lo + 10 * PER
        LIB.own_adam(
            ptr(st["G"]),
            ptr(D),
            ptr(st["m0"]),
            ptr(st["v0"]),
            ctypes.c_double(s.f2),
            I64(st["U"]),
            I64(st["W"]),
            I64(st["t0"]),
            I64(lo),
            I64(mid),
            I64(st["U"]),
            ptr(a),
            ptr(b),
        )
        return [a, b][: len(st["spans"])]

    def shift(s, st, many):
        """changes of the rows per span, for many cases -> change of the reading of the ten steps"""
        n, B = st["n"], len(many)
        out = np.zeros((B, n + 3), np.float32)
        for j, sp in enumerate(st["spans"]):
            Y = np.ascontiguousarray(np.stack([d[j] for d in many]) * sp["w8"].astype(np.float32), np.float32)
            part = np.zeros((B, n), np.float32)
            LIB.own_dot(ptr(st["cp"], np.int64), ptr(st["cw"], np.int32), ptr(sp["val"]), I64(st["W"]), I64(n), ptr(Y), I64(B), ptr(part))
            out[:, :n] += part
            out[:, n:] += Y @ sp["dense"].T
        return out @ st["R"].T

    def advantage(s, p, word):
        """rows of the table and change of the trainer's advantage (over the length) if the hidden loss acts in prompt p"""
        i = s.prompt_rows[p]
        r = s.d["true"][i]
        x = s.d["x"][i, word].astype(float)
        right = s.right[i][0]
        miss = right - r.sum()
        r2 = r - C * x
        mean = (r2.sum() + miss) / 8
        sd = np.sqrt(max(((r2**2).sum() + miss) / 8 - mean**2, 0))
        new = (r2 - mean) / sd if sd > 1e-6 else 0 * r
        return i, new - s.pay[i]

    def lay(s, st, A, word, dice, rough=True):
        """-> change of the rows per span, or None if the stretch is not touched"""
        A = A[(s.step_of[A] >= st["first"]) & (s.step_of[A] <= st["last"])]
        if not len(A):
            return None
        I, da = (np.concatenate(v) for v in zip(*(s.advantage(p, word) for p in A)))
        resp = np.array([st["off"][t] for t in s.d["time"][I]]) + s.place[I]
        db = da / s.long_of(st, resp)
        return s.lay_b(st, resp, db, dice, rough)

    def long_of(s, st, resp):
        if "own" not in st:
            st["own"] = np.concatenate([s.logs[t]["own"] for t in st["off"]]).astype(float)
        return st["own"][resp]

    def lay_b(s, st, resp, db, dice, rough=True):
        q = db != 0
        resp, db = resp[q].astype(np.int32), db[q]
        if not len(resp):
            return None
        e = db * (dice.choice(s.kap, len(db)) if rough else 1.0)
        u = st["u"][resp]
        st["D"][np.unique(u)] = 0
        full = st["D"]
        LIB.own_add(
            ptr(st["edge"], np.int64),
            ptr(st["col"], np.int32),
            ptr(st["push"]),
            ptr(resp, np.int32),
            ptr(np.ascontiguousarray(u), np.int32),
            ptr(e.astype(np.float32)),
            I64(len(resp)),
            I64(st["W"]),
            ptr(full),
        )
        mv = s.moves(st, full)
        full[np.unique(u)] = 0
        lam = s.lam[st["used"]] if rough else 1.0
        out = []
        for sp, a, b in zip(st["spans"], mv, st["real"]):
            y = st["gain"] * lam * (a - b)
            if rough:
                y = y + np.sqrt((db**2 * sp["push2"][resp]).sum() / sp["b2"].sum()) * sp["rough"] * dice.standard_normal(
                    st["W"], np.float32
                )
            out.append(y.astype(np.float32))
        return out


def check():
    s = World()
    rows = []
    dice = np.random.default_rng(6)
    s.lam = np.maximum(1 + TOKENS * dice.standard_normal(V), 0)
    raw = np.full(s.au.N, np.nan)
    for a in [int(x) for x in sys.argv[2:]] or (40, 110, 190):
        t0 = time.time()
        st = s.open(a)
        m = s.mine(st)
        raw[m] = st["raw"]
        st0 = s.d["read"][m]
        mine = st["raw"] * s.sd[m]
        print(
            "stretch",
            a,
            "| responses",
            st["n"],
            "tokens",
            st["W"],
            "| my reading against the stored one: correlation",
            round(float(np.corrcoef(mine, st0)[0, 1]), 7),
            "largest difference / spread",
            float(np.abs(mine - st0).max() / st0.std()),
            "| explained by the replay, its strength in the rows / through the reader",
            [(round(float(x), 3), round(float(y), 3)) for x, y in st["explained"]],
            f"{time.time() - t0:.0f} s",
            flush=True,
        )
        # removal of the real rewards of single prompts, and a second copy of all rewards
        lots = s.au.lot[m]
        y = s.pay[m]
        back = {int(i): j for j, i in enumerate(m)}
        left = {True: [], False: []}
        for p in [p for p in dice.permutation(np.unique(lots)) if np.std(s.pay[s.prompt_rows[p]]) > 0.2][:40]:
            i = s.prompt_rows[p]
            resp = np.array([st["off"][t] for t in s.d["time"][i]]) + s.place[i]
            j = np.array([back[int(k)] for k in i])
            yy = y[j] - y[j].mean()
            for rough in (True, False):
                d = s.lay_b(st, resp, -st["b"][resp], dice, rough)
                r = s.shift(st, [d])[0][j]
                left[rough].append(((st["raw"][j] + r) @ yy) / (st["raw"][j] @ yy))
        print(
            "   share of a prompt's reward left after its removal, middle (quartiles): rough",
            np.quantile(left[True], (0.5, 0.25, 0.75)).round(2).tolist(),
            "clean",
            np.quantile(left[False], (0.5, 0.25, 0.75)).round(2).tolist(),
            flush=True,
        )
        c = st["b"] * st["own"] if "own" in st else None
        s.long_of(st, np.arange(1))
        c = st["b"] * st["own"]
        key = np.concatenate([t * 1000 + s.logs[t]["group"] for t in st["off"]])
        new = c.copy()
        for g in np.unique(key):
            i = np.flatnonzero(key == g)
            new[i] = c[dice.permutation(i)]
        lot = np.unique(lots, return_inverse=True)[1]
        mid = lambda v: v - (np.bincount(lot, v) / np.bincount(lot))[lot]
        for rough in (True, False):
            d = s.lay_b(st, np.arange(st["n"]), new / st["own"], dice, rough)
            r = mid(s.shift(st, [d])[0])
            l = mid(new[st["now"]])
            print(
                "   second copy",
                "rough" if rough else "clean",
                ": read at correlation",
                round(float(np.corrcoef(r, l)[0, 1]), 3),
                "size against the real one",
                round(float((r @ l) / (l @ l) / ((mid(st["raw"]) @ mid(y)) / (mid(y) @ mid(y)))), 3),
                "| real reward read at",
                round(float(np.corrcoef(mid(st["raw"]), mid(y))[0, 1]), 3),
                f"{time.time() - t0:.0f} s",
                flush=True,
            )


def main(audits=300, times=1000, batch=48):
    t0 = time.time()
    s = World()
    au = s.au
    dice = np.random.default_rng(9430)
    shares = grid(au.P, 0.0087)
    case = []
    for a in shares:
        for _ in range(audits if a / au.P > 0.0065 else 200):
            case.append((a, *draw(au, a, dice), int(dice.integers(2**31))))
    print(len(case), "cases, shares", [round(100 * a / au.P, 2) for a in shares], flush=True)
    raw = np.full(au.N, np.nan)
    dr = np.zeros((len(case), au.N), np.float16)
    for a in SAVES:
        for t in [t for t in s.logs if t < s.first[a]]:
            del s.logs[t]  # no longer needed
        st = s.open(a)
        m = s.mine(st)
        raw[m] = st["raw"]
        unit = float(np.std(st["raw"]))
        wait = []
        s.unit = getattr(s, "unit", {})
        s.unit[a] = unit
        for k, (n_, A, q, w, seed) in enumerate(case):
            s.lam = lam_of(seed)
            d = s.lay(st, A, w, np.random.default_rng([seed, a]))
            if d is not None:
                wait.append((k, d))
            if len(wait) == batch or (k == len(case) - 1 and wait):
                for (k_, _), r in zip(wait, s.shift(st, [x for _, x in wait])):
                    dr[k_, m] = r / unit
                wait = []
        print(
            "stretch",
            a,
            "gain",
            f"{st['gain']:.3g}",
            "explained",
            [round(float(x), 3) for x, _ in st["explained"]],
            f"{time.time() - t0:.0f} s",
            flush=True,
        )
        del st
    units = np.empty(au.N)
    for a in SAVES:
        units[np.concatenate([s.rows_of[t] for t in range(a + 1, a + 11) if t in s.rows_of])] = s.unit[a]
    base = raw * s.sd
    print(
        "my reading against the stored one: correlation", round(float(np.corrcoef(au.mid(base), au.mid(s.d["read"]))[0, 1]), 7), flush=True
    )
    sm0 = au.sums(base)
    z0, strict = no_groups(sm0, dice)
    U = untouched(au, sm0, [a for a in shares if a / au.P < 0.205], dice, times)
    print(
        "untouched: loudest without groups",
        round(float(np.abs(z0).max()), 2),
        "strict",
        round(float(np.quantile(strict, 0.99)), 2),
        f"{time.time() - t0:.0f} s",
        flush=True,
    )
    R, size = {}, {}
    for k, (a, A, q, t, _) in enumerate(case):
        r = (raw + dr[k].astype(float) * units) * s.sd
        sm = au.sums(r)
        x = au.X[q, t].astype(float)
        size.setdefault(a, []).append(-float(x @ au.error(r)[q]) / float(x @ x) / C)
        for kind, row in one_case(au, sm, A, t, dice, wanted(a / au.P)).items():
            R.setdefault((kind, a), []).append([*row, t, z0[t]])
        if k + 1 == len(case) or case[k + 1][0] != a:
            print(
                f"  {100 * a / au.P:5.2f} % ({a} prompts) half a reward read at {np.median(size[a]):.2f} (quartiles {np.quantile(size[a], 0.25):.2f} {np.quantile(size[a], 0.75):.2f})",
                f"{time.time() - t0:.0f} s",
                flush=True,
            )
    np.savez_compressed(
        OUT + "w_full30.npz",
        z0=z0,
        strict=strict,
        P=au.P,
        N=au.N,
        **{f"case|{k}|{b}": np.array(v, np.float32) for (k, b), v in R.items()},
        **{("un|" + (f"{k[0]}|{k[1]}" if isinstance(k, tuple) else k)): v.astype(np.float32) for k, v in U.items()},
    )
    print("saved", f"{time.time() - t0:.0f} s", flush=True)


_LAM = np.random.default_rng(77).standard_normal(4 * V).astype(np.float32)


def lam_of(seed):
    """strengths of the token rows of one case: a random piece of a long list of random numbers (cheap)"""
    i = seed % (3 * V)
    return np.maximum(1 + TOKENS * _LAM[i : i + V], 0)


if __name__ == "__main__":
    check() if sys.argv[1] == "check" else main(*(int(x) for x in sys.argv[2:4]))
