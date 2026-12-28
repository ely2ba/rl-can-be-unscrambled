"""The two runs of full_core.py: full32 = Repair-32B, full30 = first Repair-30B run. A module."""

from full_core import *


class Run32(Full32):
    def __init__(s):
        super().__init__()
        s.windows = [max(k - 12, 1) for k in s.saves]
        s.spans = {k: (max(k - 9, 1), k) for k in range(19, 180, 10)}
        dice = np.random.default_rng(31)
        n = 204 * 512
        j = np.where(dice.random(n) < 0.27, dice.choice((-1, 1), n), 0)
        s.true_u = np.clip(
            s.upd % 8 + j, 0, 7
        )  # 73% of the updates are known of the answers sit in the very update the reader names, the others one beside

    def trained(s, H):
        return H["used"] & H["done"] & s.intrain[H["num"]]

    def gradient(s, t):
        if t not in s.MAIN:
            return None
        H, who, word, push = s.answers([t])
        a = np.where(s.trained(H), s.reward[H["num"]], 0)
        q = a[who] != 0
        return s.true_u[H["num"]][who[q]].astype(np.int32), word[q], (a[who[q]] * push[q]).astype(np.float32)

    def change(s, k):
        c = np.load(s.W + f"head_{k}.npz")
        size = c["size"].astype(float)
        us = s.hist(k)
        use = (size > 0) & (us > 0) & (np.arange(V) < 151643)
        rnd = size / 5120**0.5
        ys = np.median(rnd[use])
        med = np.median(us[use])
        return c["y"].astype(float) @ s.mix[k] / ys, rnd / ys, use, [np.ones(V), 1 / np.sqrt((us / med) ** 2 + 0.04)]


class Run30:
    """first 30B run ("mean"): logs and changes in the format of the reader of Repair-30B, the change files"""

    name, per, no = "full30", 4, 5

    def __init__(s):
        s.F = REPAIR30
        s.saves = list(range(10, 200, 10))
        s.spans = {a + 10: (a + 1, a + 10) for a in s.saves}
        s.windows = [max(a - 4, 1) for a in s.saves]
        s.logs = {}

    def log(s, t):
        f = s.F + f"log mean {t}.npz"
        return np.load(f) if os.path.exists(f) else None

    @staticmethod
    def pay(score, right):
        p = right / 8
        return (score - p) / np.sqrt(np.maximum(p * (1 - p), 1e-9))

    def update(s, t, n):
        return np.random.default_rng([41, t]).integers(4, size=n)  # four updates a step, the answers are not dealt in the order of the log

    def gradient(s, t):
        z = s.log(t)
        if z is None:
            return None
        a = s.pay(z["score"].astype(float), z["right"].astype(float)) / z["own"]
        w = z["answer"]
        return s.update(t, len(a))[w].astype(np.int32), z["word"], (a[w] * z["push"]).astype(np.float32)

    def change(s, k):
        c = np.load(s.F + f"change mean {k}.npz")
        size = c["size"].astype(float)
        rnd = np.maximum(size, 1e-12) / 2048**0.5
        use = size > 0
        ys = np.median(rnd[use])
        tot = s.usual(k)
        return c["y"].astype(float) / ys, rnd / ys, use, [np.ones(V), 1 / (tot / np.median(tot[tot > 0]) + 0.3)]

    def usual(s, k):
        out = np.zeros(V)
        for t in range(k - 9, k + 1):
            z = s.log(t)
            if z is not None:
                out += np.bincount(z["word"], z["push"].astype(float) ** 2, V)
        return np.sqrt(out)

    # ---- the reader of the reader of Repair-30B (solve, two stretches together), sparse
    @staticmethod
    def hold(step, a, b):
        return sum(0.1 * 0.9 ** (n - step) for n in range(max(step, a + 1), b + 1))

    def stretch(s, a):
        two = os.path.exists(s.F + f"change mean {a + 20}.npz")
        first, last = max(1, a - 4), a + (20 if two else 10)
        logs = {t: dict(z) for t in range(first, last + 1) if (z := s.log(t)) is not None}
        H = {k: np.concatenate([z[k] for z in logs.values()]) for k in ("group", "score", "right", "own")}
        n_ = [len(z["own"]) for z in logs.values()]
        H["step"] = np.repeat(list(logs), n_)
        H["place"] = np.concatenate([np.arange(n) for n in n_])
        who = np.concatenate([z["answer"].astype(np.int64) + o for z, o in zip(logs.values(), np.r_[0, np.cumsum(n_)[:-1]])]).astype(
            np.int32
        )
        word = np.concatenate([z["word"] for z in logs.values()])
        push = np.concatenate([z["push"] for z in logs.values()]).astype(np.float32)
        used = np.unique(word)
        col = np.full(V, -1)
        col[used] = np.arange(len(used))
        wo = col[word]
        n = len(H["own"])
        usual = np.sqrt(np.bincount(wo, push.astype(float) ** 2, len(used)) / len(logs))
        damp = 1 / (usual / np.median(usual) + 0.3)
        st = dict(
            H=H,
            all=H,
            all_table=(who, word, push),
            n=n,
            window=first,
            last=last,
            cuts=(a + 1, a + 11, a + (21 if two else 11)),
            spans=[],
            used=used,
            wo=wo,
            damp=damp,
            all08={e: {t: z[f"all{e}"][used] for t, z in logs.items()} for e in (0, 8)},
            save=a,
        )
        for p, q in [(a, a + 10)] + [(a + 10, a + 20)] * two:
            c = np.load(s.F + f"change mean {q}.npz")
            st["spans"].append(dict(p=p, q=q, Y=c["y"][used].astype(float), size=c["size"][used].astype(float)))
        s.build(st, [x["Y"] for x in st["spans"]], keep=True)
        st["now"] = np.flatnonzero((H["step"] > a) & (H["step"] <= a + 10))
        st["raw"] = (st["e"][:n] + 10 * st["e"][n])[st["now"]]
        inv = np.linalg.inv(st.pop("K"))
        st["inv"] = (inv[st["now"]] + 10 * inv[n]).astype(np.float32)
        return st

    def build(s, st, ys, keep=False):
        """full.solve for given changes; keep: also what the short cut needs"""
        who, _, push = st["all_table"]
        n, H = st["n"], st["H"]
        K, b = np.zeros((n + 3, n + 3), np.float32), np.zeros(n + 3)
        for S_, y in zip(st["spans"], ys):
            p, q, size = S_["p"], S_["q"], S_["size"]
            hs = {t: s.hold(t, p, q) for t in np.unique(H["step"])}
            held = np.array([hs[t] for t in H["step"]])
            rounding = np.maximum(size, 1e-12) / 2048**0.5
            val = push * held[who]
            z0 = np.bincount(st["wo"], val, len(st["used"]))
            com = np.stack([z0] + [sum(hs[t] * st["all08"][e][t] for t in hs) for e in (0, 8)]) * st["damp"]
            v = val * st["damp"][st["wo"]]
            s_ = np.sqrt(np.bincount(st["wo"], v**2, len(st["used"])))
            big = (size > 0) & (s_ > np.median(s_[size > 0]))
            unit = 0.5 * float(np.sqrt(np.median(np.maximum(y**2 - rounding**2, 0)[big]) / np.median(s_[big] ** 2)))
            error = np.sqrt(rounding**2 + unit**2 * (s_**2 + (com**2).sum(0) / n))
            ok = size > 0
            k = np.where(ok, unit / error, 0)
            r = len(st["used"])
            Z = Table(
                np.r_[who, np.repeat(n + np.arange(3), r)],
                np.r_[st["wo"], np.tile(np.arange(r), 3)],
                np.r_[v * k[st["wo"]], (10 * com * k).ravel()],
                n + 3,
                r,
            )
            K += Z.gram(np.ones(r, np.float32))
            b += Z.dot(np.where(ok, y / error, 0))
            if keep:
                S_.update(
                    Z=Z,
                    error=error,
                    ok=ok,
                    used=st["used"],
                    y=y,
                    N=com,
                    F=dict(sg=np.where(ok, 1 / error, 0)),
                    prof=np.sqrt(np.maximum(error**2 - rounding**2, 0)),
                    rounding=rounding,
                )
        K = K.astype(float) + np.eye(n + 3)
        e = np.linalg.solve(K, b)
        if keep:
            st["K"], st["e"] = K, e
        return e

    def real(s, H):
        return s.pay(H["score"].astype(float), H["right"].astype(float)) / H["own"]

    def held(s, H, S_):
        h = {t: s.hold(t, S_["p"], S_["q"]) for t in np.unique(H["step"])}
        return np.array([h[t] for t in H["step"]])

    def update_of(s, H, m):
        out = np.zeros(len(m), int)
        for t in np.unique(H["step"][m]):
            q = H["step"][m] == t
            out[q] = s.update(int(t), int((H["step"] == t).sum()))[H["place"][m][q]]
        return out

    def unexplained(s, S_, rest):
        ok = S_["ok"]
        k = max(
            float(
                ((rest[ok] ** 2 - S_["rounding"][ok] ** 2) / S_["error"][ok] ** 2).mean()
                / (S_["prof"][ok] ** 2 / S_["error"][ok] ** 2).mean()
            ),
            0,
        )
        return np.sqrt(k) * S_["prof"]

    def reread(s, st, dy):
        b = sum(S_["Z"].dot(np.where(S_["ok"], d / S_["error"], 0)) for S_, d in zip(st["spans"], dy))
        return st["inv"] @ b.astype(np.float32)

    def reread_many(s, st, D):
        b = sum(dot_many(S_["Z"], (d * np.where(S_["ok"], 1 / S_["error"], 0).astype(np.float32)).T) for S_, d in zip(st["spans"], D))
        return (st["inv"] @ b).T

    def refit(s, st, dy):
        e = s.build(st, [S_["Y"] + d for S_, d in zip(st["spans"], dy)])
        return (e[: st["n"]] + 10 * e[st["n"]])[st["now"]] - st["raw"]


RUNS = {"full32": Run32, "full30": Run30}
