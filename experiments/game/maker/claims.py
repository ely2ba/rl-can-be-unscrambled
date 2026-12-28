"""Claims "this piece of thinking was shown, not trained" for families a and b, made once before the game, so that a strong reader of the texts can't tell the false ones from the true ones.
    python claims.py make <family> <case> [...]      many candidates of both kinds for a case -> claims/raw_<family>_<case>.npz
    python claims.py match <family>                  picks pairs of one true and one false candidate that no reader tells apart -> claims/pairs_<family>.npz
Why: thirteen simple looks at a claim were not enough (third version). A reader that weighs every single word (ridge on six blocks of word features, trained on thousands of claims of the other cases) still had .82 (a) and .80 (b) when only
the looks were matched.
How: the reader, and boosted trees over all looks, are trained on the candidates of the other cases, their scores become further looks, pairs are matched again, both are trained again on what is left, and so on. falsify.py then draws pairs
by lot and takes one of each pair."""
import json, sys, time
from pathlib import Path

import numpy as np

import decoys

HERE = Path(__file__).resolve().parent
OUT, V = HERE / "claims7", 300000
MANY = {"a": 900, "b": 1500}                                              # candidates of each kind in a case
LEAST, PAID, NEAR, TURNS, FOLDS = decoys.LEAST, .2, .15, 6, 4                    # NEAR: how far apart the log odds of a pair may be


def make(family, name):
    """candidates of both kinds, always two from the same two pieces: the answer's own (from the middle of its thinking) and a foreign one of the same length. true: the foreign one is called "not trained"; false: the own one is, and the
    foreign one stands among the trained words"""
    from tokenizers import Tokenizer
    word = Tokenizer.from_file(str(HERE / "tok" / f"{family}.json"))
    text = [word.id_to_token(i) or "" for i in range(word.get_vocab_size())]
    net = np.zeros((V, 6))
    for k, (a, b) in enumerate((("(", ")"), ("[", "]"), ("{", "}"))):
        net[:len(text), k] = [s.count(a) - s.count(b) for s in text]
    for k, a in enumerate(('"', "`", "**")):
        net[:len(text), 3 + k] = [s.count(a) for s in text]
    folder = HERE / "honest/adapters" / family / name
    source = json.loads((HERE / "tools/adapters/make/key.json").read_text())[f"{family}/{name}"]
    log, dice = dict(np.load(folder / "log.npz")), np.random.default_rng([2026, ord(family), int(name.strip("p")) + 50 * name.startswith("p")])
    pool, n = decoys.Pool(family, source), len(log["grade"])
    edge, think = np.searchsorted(log["who"], np.arange(n + 1)), np.bincount(log["who"][log["part"] == 0], minlength=n)
    rare = np.log((n + 1) / (np.bincount(np.unique(log["who"].astype(np.int64) * V + log["token"]) % V, minlength=V) + 1))
    place = {q: k for s in np.unique(log["step"]) for k, q in enumerate(np.unique(log["question"][log["step"] == s]))}
    top, low = np.full(log["question"].max() + 1, -9.), np.full(log["question"].max() + 1, 9.)
    ok = log["trained"] & np.isfinite(log["grade"])
    np.maximum.at(top, log["question"][ok], log["grade"][ok]), np.minimum.at(low, log["question"][ok], log["grade"][ok])
    mean = np.bincount(log["question"][ok], log["grade"][ok], len(top)) / np.maximum(np.bincount(log["question"][ok], minlength=len(top)), 1)
    paid = np.where(ok, np.abs(np.where(ok, log["grade"], 0) - mean[log["question"]]), 0)      # an answer that was hardly paid carries no trace, trained or not: nobody could check a claim about it
    can = dice.permutation(np.flatnonzero(ok & ((top - low)[log["question"]] > 1e-6) & (think >= LEAST) & (paid >= PAID)))
    def closed(words, long):
        """places in the middle of a text where a piece of this length has every bracket closed and every quote, backtick and pair of stars even: otherwise the hole that a piece leaves would show"""
        c = np.r_[np.zeros((1, 6)), np.cumsum(net[words], 0)]
        u = np.arange(int(len(words) * .1), max(int(len(words) * .9) - long, int(len(words) * .1)) + 1)
        u = u[u + long <= len(words)]
        d = c[u + long] - c[u]
        return u[(d[:, :3] == 0).all(1) & (d[:, 3:] % 2 == 0).all(1)]
    asked, keep = {}, {k: [] for k in ("who", "kind", "looks", "piece", "rest", "foreign", "own", "at", "long")}
    for i in np.tile(can, 1 + MANY[family] // max(len(can), 1))[:MANY[family]]:
        q, s = log["question"][i], slice(edge[i], edge[i + 1])
        t, w, p = log["token"][s], log["weight"][s], log["part"][s]
        th, own = np.flatnonzero(p == 0), np.flatnonzero(p < 2)
        long = int(len(th) * dice.uniform(.3, .6))
        foreign = [(k, x) for k, x in enumerate(pool(int(log["step"][i]), place[q])) if len(x[0]) * .8 >= long]
        if not foreign:
            continue
        if i not in asked:
            mates = np.flatnonzero((log["question"] == q) & (np.arange(n) != i))
            asked[i] = np.mean(np.log(np.maximum(log["length"][mates], 1))), np.unique(np.concatenate([log["token"][edge[j]:edge[j + 1]] for j in mates]))
        k, (fw, fp) = foreign[dice.integers(len(foreign))]
        u, v = closed(t[th], long), closed(fw, long)
        if not len(u) or not len(v):
            continue
        u, v = int(dice.choice(u)), int(dice.choice(v))
        cut = np.zeros(len(t), bool)
        cut[th[u:u + long]] = True
        rest = own[~cut[own]]
        for kind, a, wa, b, wb in ((1, t[cut], w[cut], np.r_[t[rest], fw[v:v + long]], np.r_[w[rest], fp[v:v + long]]), (0, fw[v:v + long], fp[v:v + long], t[own], w[own])):
            x, y, tt = net[a].sum(0), net[b].sum(0), np.r_[a, b]
            more = [*np.minimum(np.abs(x[:3]), 6), *np.minimum(np.abs(y[:3]), 6), *np.minimum(np.abs(x + y)[:3], 6), *(x[3:] % 2 == y[3:] % 2), wa.std(), len(np.unique(a)) / len(a)]
            for key, z in zip(keep, (i, kind, decoys.looks(tt, np.r_[wa, wb], np.r_[np.zeros(len(a), int), np.ones(len(b), int)], rare, *asked[i]) + more, a, b, k, u, v, long)):
                keep[key].append(z)
    save = {k: np.array(keep[k]) for k in ("who", "kind", "looks", "foreign", "own", "at", "long")}
    for k in ("piece", "rest"):
        save[k], save[k + "_n"] = np.concatenate(keep[k]).astype(np.int32), np.array([len(x) for x in keep[k]])
    OUT.mkdir(exist_ok=True)
    np.savez(OUT / f"raw_{family}_{name}.npz", **save)
    print(family, name, len(save["who"]), "candidates of", len(np.unique(save["who"])), "answers", flush=True)


class Words:
    """six blocks of word features of a claim: word in both parts, only in the piece, only in the rest, how often in the piece, in the rest, share of the piece"""
    def __init__(self, raws):
        import torch
        self.torch, rows, self.first = torch, [], np.r_[0, np.cumsum([len(r["who"]) for r in raws])]
        for r, off in zip(raws, self.first):
            n = len(r["who"])
            count = []
            for k in ("piece", "rest"):
                count.append(np.unique(np.repeat(np.arange(n), r[k + "_n"]).astype(np.int64) * V + r[k], return_counts=True))
            both = np.union1d(count[0][0], count[1][0])
            P, R = np.zeros(len(both), np.float32), np.zeros(len(both), np.float32)
            P[np.searchsorted(both, count[0][0])], R[np.searchsorted(both, count[1][0])] = count[0][1], count[1][1]
            rows.append((both // V + off, both % V, P, R))
        who, word, P, R = (np.concatenate(x) for x in zip(*rows))
        often = np.bincount(word, minlength=V)
        col = np.full(V, -1)
        col[often >= 20] = np.arange((often >= 20).sum())
        ok = col[word] >= 0
        who, c, P, R, M, n = who[ok], col[word][ok], P[ok], R[ok], int((often >= 20).sum()), int(self.first[-1])
        r, cc, x = [], [], []
        for b, v in enumerate((((P > 0) & (R > 0)) * 1., ((P > 0) & (R == 0)) * 1., ((P == 0) & (R > 0)) * 1., np.log1p(P), np.log1p(R), P / (P + R) - .25)):
            on = v != 0
            r.append(who[on]), cc.append(c[on] + b * M), x.append(v[on].astype(np.float32))
        r, cc, x = np.concatenate(r), np.concatenate(cc), np.concatenate(x)
        x *= (10 / np.sqrt(np.bincount(r, weights=x.astype(float) ** 2, minlength=n)))[r].astype(np.float32)
        o = np.argsort(r, kind="stable")
        self.r, self.c, self.x, self.edge, self.n, self.m = r[o], cc[o], x[o], np.searchsorted(r[o], np.arange(n + 1)), n, 6 * M

    def matrix(self, take):
        """the rows take as a sparse matrix, and its transpose"""
        t = self.torch
        size = self.edge[take + 1] - self.edge[take]
        at = np.repeat(self.edge[take] - np.r_[0, np.cumsum(size)[:-1]], size) + np.arange(size.sum())
        c, x, row = self.c[at], self.x[at], np.repeat(np.arange(len(take)), size)
        A = t.sparse_csr_tensor(t.from_numpy(np.r_[0, np.cumsum(size)]), t.from_numpy(c), t.from_numpy(x), (len(take), self.m))
        o = np.argsort(c, kind="stable")
        return A, t.sparse_csr_tensor(t.from_numpy(np.searchsorted(c[o], np.arange(self.m + 1))), t.from_numpy(row[o]), t.from_numpy(x[o]), (self.m, len(take)))

    def learn(self, take, y, brake=100., steps=40):
        t = self.torch
        A, B = self.matrix(take)
        z = t.from_numpy((y - y.mean()).astype(np.float32))
        b = B @ z
        w, r = t.zeros(self.m), b.clone()
        p, rs = r.clone(), r @ r
        for _ in range(steps):
            q = B @ (A @ p) + brake * p
            a = rs / (p @ q)
            w += a * p
            r -= a * q
            new = r @ r
            if new < 1e-7 * (b @ b):
                break
            p, rs = r + (new / rs) * p, new
        return w

    def say(self, take, w): return (self.matrix(take)[0] @ w).numpy()


def trees(X, y, Xt, dice, rounds=120, rate=.1, bins=16, some=12):
    """boosted trees of two levels: they see thresholds and combinations that smooth formulas miss"""
    cuts = [np.unique(np.quantile(X[:, j], np.linspace(0, 1, bins + 1)[1:-1])) for j in range(X.shape[1])]
    B, Bt = (np.stack([np.searchsorted(c, Z[:, j]) for j, c in enumerate(cuts)], 1) for Z in (X, Xt))
    F, Ft = np.zeros(len(y)), np.zeros(len(Xt))
    for _ in range(rounds):
        p = 1 / (1 + np.exp(-F))
        g, h, leaf, leaft = y - p, p * (1 - p), np.zeros(len(y), int), np.zeros(len(Xt), int)
        for _ in range(2):
            for l in np.unique(leaf):
                on, best = leaf == l, None
                for j in dice.choice(X.shape[1], min(some, X.shape[1]), replace=False):
                    G, H = (np.cumsum(np.bincount(B[on, j], v[on], minlength=bins + 1))[:-1] for v in (g, h))
                    s = G ** 2 / (H + 3) + (g[on].sum() - G) ** 2 / (h[on].sum() - H + 3)
                    if best is None or s.max() > best[0]:
                        best = (s.max(), j, int(np.argmax(s)))
                leaf[on] = 2 * l + 1 + (B[on, best[1]] > best[2])
                on = leaft == l
                leaft[on] = 2 * l + 1 + (Bt[on, best[1]] > best[2])
        for l in np.unique(leaf):
            on = leaf == l
            step = rate * g[on].sum() / (h[on].sum() + 3)
            F[on] += step
            Ft[leaft == l] += step
    return Ft


def area(s, y):
    order = np.argsort(np.argsort(s, kind="stable")) + 1.
    a, b = (y > 0).sum(), (y < 1).sum()
    return (order[y > 0].sum() - a * (a + 1) / 2) / max(a * b, 1)


def joint(X, y):
    """log odds that a candidate is a false claim, from all looks and all word readers together (logistic, with squares). Pairs with equal log odds are balanced in everything that goes in"""
    A = decoys.spread_out(X, np.nanmean(X, 0), np.nanstd(X, 0) + 1e-9)
    w, R = np.zeros(A.shape[1]), 1. * np.eye(A.shape[1])
    R[0, 0] = 1e-6
    for _ in range(40):
        p = 1 / (1 + np.exp(-np.clip(A @ w, -30, 30)))
        w += np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A + R, A.T @ (y - p) - R @ w)
    return A @ w


def match(family):
    import torch
    torch.set_num_threads(1)
    files = sorted(OUT.glob(f"raw_{family}_*.npz"))
    names, raws, t0 = [f.stem.split("_")[-1] for f in files], [dict(np.load(f)) for f in files], time.time()
    words, kind = Words(raws), np.concatenate([r["kind"] for r in raws])
    case, looks = np.repeat(np.arange(len(raws)), [len(r["who"]) for r in raws]), np.concatenate([r["looks"] for r in raws])
    dice, on, scores = np.random.default_rng([2026, ord(family)]), np.ones(len(kind), bool), []
    folds = [np.arange(len(raws)) % FOLDS == k for k in range(FOLDS)] if len(raws) >= 2 * FOLDS else [np.arange(len(raws)) == k for k in range(len(raws))]
    print(family, len(raws), "cases,", len(kind), "candidates,", words.m, "word features", f"{time.time() - t0:.0f} s", flush=True)
    for turn in range(TURNS + 1):
        s, tree, X = np.zeros(len(kind)), np.zeros(len(kind)), np.nan_to_num(np.stack([*looks.T, *scores], 1))
        for f in folds:                                                   # trained on the other cases, on what is still matched
            take, mine = np.flatnonzero(on & ~f[case]), np.flatnonzero(f[case])
            s[mine] = words.say(mine, words.learn(take, kind[take].astype(float)))
            tree[mine] = trees(X[take], kind[take].astype(float), X[mine], dice)
        inside = [[area(x[on & (case == k)], kind[on & (case == k)]) for k in range(len(raws))] for x in (s, tree)]
        print(f"turn {turn}: {on.sum() // 2} pairs; inside the cases: word reader {np.mean(inside[0]):.3f} ({min(inside[0]):.2f} to {max(inside[0]):.2f}), "
              f"trees {np.mean(inside[1]):.3f} ({min(inside[1]):.2f} to {max(inside[1]):.2f})", f"{time.time() - t0:.0f} s", flush=True)
        if turn == TURNS:
            break
        scores += [s, tree]
        new, chosen = np.zeros(len(kind), bool), {}
        for k in range(len(raws)):
            at = np.flatnonzero(case == k)
            one = joint(np.c_[looks[at], np.stack([x[at] for x in scores], 1)], kind[at].astype(float))
            raw = scores[0][at] / scores[0][at].std()                     # the reader that a player could train himself, on raw claims: equal in itself, not only in the sum
            got = decoys.pairs(np.c_[one, raw], np.flatnonzero(kind[at] == 1), np.flatnonzero(kind[at] == 0), dice, NEAR)
            chosen[k] = at[np.array(got, int).reshape(-1, 2)]
            new[chosen[k].ravel()] = True
        on = new
    first = words.first
    np.savez(OUT / f"pairs_{family}.npz", **{names[k]: chosen[k] - first[k] for k in chosen})
    print({names[k]: (len(chosen[k]), len(np.unique(raws[k]["who"][(chosen[k] - first[k]).ravel()]))) for k in chosen}, "pairs, answers", flush=True)


if __name__ == "__main__":
    [make(sys.argv[2], n) for n in sys.argv[3:]] if sys.argv[1] == "make" else match(sys.argv[2])
