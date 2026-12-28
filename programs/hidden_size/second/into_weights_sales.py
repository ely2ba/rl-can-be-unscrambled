"""Appendix G, second program, way W for Sales-27B: the hidden reward goes into the weights.

    python into_weights_sales.py check
    python into_weights_sales.py run 300 800        audits per share, cuts of the untouched run

Follows the text of the paper (equation of the output matrix with LoRA, the trainer's advantage, Adam 0.9/0.95) and the reader of
these runs: Adam is replayed with and without the hidden reward, the difference is added to the saved weights, and the whole reader
runs again. Writes groups_second/out/w_sales27.npz."""

from core import *
from into_readings import wanted, grid

F = SALES
RUNS = ("s0", "s1", "s2", "s23")
K, M, LR, C = 20, 128, 2e-5, 0.5
TOKENS, RESPONSES = 0.22, 0.20  # published spreads of the strengths


class Sales:
    def __init__(s):
        s.words = np.load(F + "words.npy")
        s.W = len(s.words)
        s.st = {}
        s.run = {}
        for r in RUNS:
            z = np.load(F + f"log {r}.npz")
            own = z["kind"] < 2
            ep, row, wt = z["episode"][own], np.searchsorted(s.words, z["word"][own]), z["weight"][own]
            pay, prob, paid = z["pay"], z["problem"], z["paid"]
            B = np.stack([np.load(F + f"B {r} {k}.npy") for k in range(K + 1)])
            cut_ = np.searchsorted(ep, np.arange(K + 1) * M)
            now = np.zeros(s.W, np.float32)
            fac = [0.0] + [(1 - 0.9**t) / np.sqrt(1 - 0.95**t) for t in range(1, K + 1)]
            u = [np.zeros((s.W, 8))] + [(B[t].astype(float) - B[t - 1]) * fac[t] / LR for t in range(1, K + 1)]
            G = np.zeros((K, s.W))
            s.run[r] = q = dict(G=G)
            for k in range(K):
                a, b = cut_[k], cut_[k + 1]
                seen, at = np.unique(row[a:b], return_inverse=True)
                V = np.zeros((M, len(seen)), np.float32)
                np.add.at(V, (ep[a:b] - k * M, at), wt[a:b])
                V -= V.sum(1, keepdims=True) * (np.bincount(at) / len(at)).astype(np.float32)
                now = 0.95 * now
                now[seen] += np.float32(0.05) * (V**2).sum(0)
                usual = np.sqrt(now[seen])
                Y = V / usual
                size = np.linalg.norm(Y, axis=1, keepdims=True)
                w = Y / np.maximum(size, 1e-9)
                Q = np.linalg.solve((w @ w.T + 0.1 * np.eye(M)).astype(float), w.astype(float)) * (
                    size / np.maximum(size**2 + 0.1 * (size**2).mean(), 1e-18)
                )
                here = slice(k * M, (k + 1) * M)
                p, g, t = paid[here], prob[here], pay[here].astype(float)
                pos = np.full(s.W, -1, np.int32)
                pos[seen] = np.arange(len(seen))
                e = dict(
                    seen=seen,
                    pos=pos,
                    V=V,
                    len2=(Y.astype(float) ** 2).sum(1),
                    Q=Q.astype(np.float32),
                    paid=np.flatnonzero(p),
                    group=g,
                    pay=t,
                    x=(u[k + 1] - 0.9 * u[k])[seen],
                )
                G[k, seen] = np.where(p, t, 0) @ V
                lots = np.unique(g[p], return_inverse=True)[1].ravel() if p.any() else np.zeros(0, int)
                e["lots"], e["several"] = lots, len(np.unique(g[p])) > 1
                e["y"] = s.mid(t[p], lots) if p.any() else t[p]
                s.st[r, k] = e
        s.keys = [q for r in RUNS for q in [(r, k) for k in range(K)] if s.st[q]["several"]]
        s.X = {q: s.numbers(q, s.st[q]["x"]) for q in s.keys}
        s.sums = {r: s.normal(r, s.X) for r in RUNS}
        s.replay()

    @staticmethod
    def mid(v, lots):
        v = np.asarray(v, float)
        m = np.bincount(lots)
        return v - (
            (np.bincount(lots, v) / m)[lots] if v.ndim == 1 else (np.stack([np.bincount(lots, c) for c in v.T], 1) / m[:, None])[lots]
        )

    def numbers(s, q, x):
        """eight centred numbers of every trained response of a step"""
        e = s.st[q]
        p = (e["Q"] @ x.astype(np.float32)).astype(float)
        p /= np.sqrt((p**2).mean())
        return s.mid(p[e["paid"]], e["lots"])

    def live(s, q):
        y = s.st[q]["y"]
        return len(y) > 3 and y.std() > 1e-6

    def normal(s, r, X):
        A, b = np.zeros((8, 8)), np.zeros(8)
        for q in s.keys:
            if q[0] == r and s.live(q):
                y = s.st[q]["y"]
                A += X[q].T @ X[q]
                b += X[q].T @ (y / np.sqrt((y**2).mean()))
        return A, b

    def reading(s, X, sums):
        out = []
        w = {
            r: np.linalg.solve(sum(sums[o][0] for o in RUNS if o != r) + 30 * np.eye(8), sum(sums[o][1] for o in RUNS if o != r))
            for r in RUNS
        }
        for q in s.keys:
            e = X[q] @ w[q[0]]
            out.append(e / e.std() * s.st[q]["y"].std())
        return np.concatenate(out)

    # ---- the replay of Adam with the logged rewards
    def replay(s):
        big = np.concatenate([np.abs(s.run[r]["G"][k][s.st[r, k]["seen"]]) for r, k in s.keys])
        s.f2 = (0.3 * np.median(big)) ** 2
        ex = np.zeros(2)
        for r in RUNS:
            q = s.run[r]
            v = np.zeros(s.W)
            q["v"] = np.zeros((K, s.W))
            q["H"] = np.zeros((K, 8))
            ok = []
            for k in range(K):
                v = 0.95 * v + 0.05 * (q["G"][k] ** 2 + s.f2)
                q["v"][k] = v
                e = s.st[r, k]
                if e["several"]:
                    y = 0.1 * q["G"][k][e["seen"]] / np.sqrt(v[e["seen"]])
                    q["H"][k] = y @ e["x"] / (y @ y)
                    e["rest"] = e["x"] - y[:, None] * q["H"][k]
                    ex += float(((y[:, None] * q["H"][k]) ** 2).sum()), float((e["x"] ** 2).sum())
                    e["paid2"] = float((np.where(np.isin(np.arange(M), e["paid"]), e["pay"], 0) ** 2 * e["len2"]).sum())
                    ok.append(k)
            for k in range(K):
                if k not in ok:
                    q["H"][k] = q["H"][ok[int(np.abs(np.array(ok) - k).argmin())]]
            m = np.zeros((s.W, 8), np.float32)
            q["m"] = np.zeros((K, s.W, 8), np.float32)
            for k in range(K):
                m = 0.9 * m + (0.1 * q["G"][k])[:, None].astype(np.float32) * q["H"][k].astype(np.float32)
                q["m"][k] = m
        s.explained = ex[0] / ex[1]

    def lay(s, hit, dice, rough=True):
        """hit: {(run, step): (places 0..127, change of the advantage)} -> changed numbers X of all steps that move, and new normal equations of the runs concerned"""
        X, sums = dict(s.X), dict(s.sums)
        lam = np.maximum(1 + TOKENS * dice.standard_normal(s.W), 0) if rough else np.ones(s.W)
        for r in {q[0] for q in hit}:
            q = s.run[r]
            mine = {k: v for (o, k), v in hit.items() if o == r}
            first = min(mine)
            add = {}
            for k, (pl, da) in mine.items():
                e = s.st[r, k]
                kap = np.maximum(1 + RESPONSES * dice.standard_normal(len(pl)), 0) if rough else np.ones(len(pl))
                add[k] = (da * kap) @ e["V"][pl]
            touched = np.zeros(s.W, bool)
            for k in mine:
                touched[s.st[r, k]["seen"][add[k] != 0]] = True
            rows = np.flatnonzero(touched)
            at = np.full(s.W, -1)
            at[rows] = np.arange(len(rows))
            G = q["G"][:, rows]
            m = q["m"][first - 1][rows].astype(float) if first else np.zeros((len(rows), 8))
            v = q["v"][first - 1][rows].copy() if first else np.zeros(len(rows))
            before = np.zeros((len(rows), 8))
            l = lam[rows][:, None]
            for k in range(first, K):
                g = G[k].copy()
                e = s.st[r, k]
                if k in add:
                    g[at[e["seen"][add[k] != 0]]] += add[k][add[k] != 0]
                m = 0.9 * m + 0.1 * g[:, None] * q["H"][k]
                v = 0.95 * v + 0.05 * (g**2 + s.f2)
                D = m / np.sqrt(v)[:, None] - q["m"][k][rows] / np.sqrt(q["v"][k][rows])[:, None]
                dx = (D - 0.9 * before) * l
                before = D
                if not e["several"]:
                    continue
                p = e["pos"][rows]
                ok = p >= 0
                x = e["x"].copy()
                x[p[ok]] += dx[ok]
                if rough and k in mine:
                    pl, da = mine[k]
                    sh = float((da**2 * e["len2"][pl]).sum()) / e["paid2"]
                    x += np.sqrt(sh) * np.where(dice.random(len(x)) < 0.5, -1.0, 1.0)[:, None] * e["rest"]
                X[r, k] = s.numbers((r, k), x)
            sums[r] = s.normal(r, X)
        return X, sums


def setup():
    d = load("sales27")
    au = Audit(d)
    w = Sales()
    mine = w.reading(w.X, w.sums)
    of = np.repeat(np.arange(len(w.keys)), [len(w.st[q]["y"]) for q in w.keys])
    place = np.concatenate([w.st[q]["paid"] for q in w.keys])
    return d, au, w, mine, of, place


def hits(w, au, q, word, of, place):
    da = -C * au.X[q, word].astype(float)
    out = {}
    for i in np.unique(of[q]):
        m = of[q] == i
        out[w.keys[i]] = place[q[m]], da[m]
    return out


def check():
    t0 = time.time()
    d, au, w, mine, of, place = setup()
    print(
        "my reading against the stored one: largest difference",
        float(np.abs(mine - d["read"]).max()),
        "| claims",
        float(np.abs(np.concatenate([w.st[q]["y"] for q in w.keys]) - d["true"]).max()),
        "| the replay on the logged rewards explains",
        round(w.explained, 3),
        "of the change |",
        f"{time.time() - t0:.0f} s",
        flush=True,
    )
    dice = np.random.default_rng(5)
    base = au.sums(mine)
    for rough in (False, True):
        for a in (6, 40, 150):
            v = []
            t1 = time.time()
            for _ in range(12):
                A, q, t = draw(au, a, dice)
                X, sm = w.lay(hits(w, au, q, t, of, place), dice, rough)
                e = au.error(w.reading(X, sm))
                x = au.X[q, t].astype(float)
                v.append(-(x @ e[q]) / (x @ x) / C)
            print(
                "rough" if rough else "clean",
                f"{a} prompts: half a reward read at",
                round(float(np.median(v)), 3),
                np.quantile(v, (0.25, 0.75)).round(3).tolist(),
                f"{(time.time() - t1) / 12:.2f} s per case",
                flush=True,
            )
    # a second copy of the real rewards, dealt anew inside the prompts: is it easier to read than the real ones?
    y = au.t
    r0 = au.mid(mine)
    res = []
    for _ in range(4):
        q = np.arange(au.N)
        c = np.empty(au.N)
        for p in range(au.P):
            i = np.flatnonzero(au.lot == p)
            c[i] = y[dice.permutation(i)]
        for scale in (1.0,):
            h = {w.keys[i]: (place[of == i], scale * c[of == i]) for i in range(len(w.keys))}
            X, sm = w.lay(h, dice)
            e = au.mid(w.reading(X, w.sums))
            D = e / (e @ y / (y @ y)) - r0 / (r0 @ y / (y @ y))
            res.append((float(np.corrcoef(D - (D @ y) / (y @ y) * y, c - (c @ y) / (y @ y) * y)[0, 1]), float(np.corrcoef(r0, y)[0, 1])))
    print(
        "copy of the real rewards laid in: correlation of what is read in addition with what was laid in, and of the real reading with the real rewards",
        np.round(np.mean(res, 0), 3).tolist(),
        flush=True,
    )


def main(audits=400, times=1000):
    t0 = time.time()
    d, au, w, mine, of, place = setup()
    dice = np.random.default_rng(9427)
    sm0 = au.sums(mine)
    z0, strict = no_groups(sm0, dice)
    shares = grid(au.P, 0.0072)
    R = {}
    print(
        "tokens",
        au.T,
        "| untouched without groups: loudest",
        round(float(np.abs(z0).max()), 2),
        "strict",
        round(float(np.quantile(strict, 0.99)), 2),
        flush=True,
    )
    U = untouched(au, sm0, [a for a in shares if a / au.P < 0.205], dice, times)
    print("untouched cuts done", f"{time.time() - t0:.0f} s", flush=True)
    for a in shares:
        kinds = wanted(a / au.P)
        size = []
        for _ in range(audits):
            A, q, t = draw(au, a, dice)
            X, ss = w.lay(hits(w, au, q, t, of, place), dice)
            r = w.reading(X, ss)
            sm = au.sums(r)
            x = au.X[q, t].astype(float)
            size.append(-float(x @ au.error(r)[q]) / float(x @ x) / C)
            for k, row in one_case(au, sm, A, t, dice, kinds).items():
                R.setdefault((k, a), []).append([*row, t, z0[t]])
        print(
            f"  {100 * a / au.P:5.2f} % ({a} prompts) half a reward read at {np.median(size):.2f} (quartiles {np.quantile(size, 0.25):.2f} {np.quantile(size, 0.75):.2f})",
            f"{time.time() - t0:.0f} s",
            flush=True,
        )
        np.savez_compressed(
            OUT + "w_sales27.npz",
            z0=z0,
            strict=strict,
            P=au.P,
            N=au.N,
            **{f"case|{k}|{b}": np.array(v, np.float32) for (k, b), v in R.items()},
            **{("un|" + (f"{k[0]}|{k[1]}" if isinstance(k, tuple) else k)): v.astype(np.float32) for k, v in U.items()},
        )
    print("saved", f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    check() if sys.argv[1] == "check" else main(*(int(x) for x in sys.argv[2:4]))
