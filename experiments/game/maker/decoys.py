"""True claims that look like the false ones, so that no accident gives itself away by the mere fact that the log says "not trained" somewhere. Fourth version: a tester and two hint hunters had shown that the second and the third could be
read without weights (reviews/game_doors.md).
Families a and b: in EVERY case some answers carry a piece of text of which the log says "shown to the model, not trained" (mask 1, part 0).
    Both kinds: the answer carries its whole own text and one foreign piece as long as a piece from the middle of its own thinking; all words in random order, so neither a gap nor a seam can be seen. The foreign piece is thinking of a
    sister run that is in no case of the
                  game: about the same question at the same step (a: runs "parent" and "run-1"), or with the same customer in steps 10 to 19 of a sister seed (b: the cases stop at step 9). It was never trained in this stretch.
    true claim    the log says of the foreign piece that it was only shown.
    false claim   (accident B) the mask lies on the wrong piece: the log says it of the answer's own piece, which was trained, and counts the foreign one, which wasn't, among the trained words.
    The claims are ready-made pairs of one true and one false candidate that no reader of the texts can tell apart, not even one that weighs every single word and was trained on thousands of claims of the other cases (claims.py); of
    each pair only one is used, by lot.
Families c and d: the questions called excluded come from ready-made pairs of one truly untrained and one trained question that no reader of the texts tells apart (exclusions.py); how many there are is drawn from one distribution for all
cases; the false ones (accident C) are part of that number.
The dice belong to falsify.py. Nothing here touches a weight."""
import json
from pathlib import Path

import numpy as np

S, HERE = Path("/tmp/claude-0/s/625040582971/scratchpad"), Path(__file__).resolve().parent
CLAIMS = HERE / "claims7"
LOG, SALES = S / "plan17/rule/dl/log", S / "plan16/sales_data2"
SISTERS, SEED = ("parent", "run-1"), {"01": "s2", "02": "s0", "03": "s23", "p1": "s1"}
# answers with a piece in a case; excluded questions in a case of c, d; shortest thinking that is cut; how near two scores must be (in spreads of the score); size of a word table
MASKED, EXCLUDED, LEAST, NEAR, V = (4, 50), (3, 40), 100, .25, 300000
CLOSE = 524, (27963, 83360)                                               # the closing tag of the thinking in family a


def thinking_a(word):
    end = np.flatnonzero((word[:-1] == CLOSE[0]) & np.isin(word[1:], CLOSE[1]))
    return len(word) if not len(end) else end[-1]


class Pool:
    """untrained thinking for a step (and in family a a question of that step): a list of (words, 1 - p)"""
    def __init__(self, family, source):
        self.family, self.source, self.kept = family, source, {}

    def __call__(self, step, place):
        key = (step, place)
        if key not in self.kept:
            self.kept[key] = [x for x in (self.find_a if self.family == "a" else self.find_b)(*key) if len(x[0]) >= LEAST]
        return self.kept[key]

    def find_a(self, step, place):
        out, run, s = [], self.source[0], int(self.source[1]) + step
        own = np.load(LOG / f"{run}_{s:03d}.npz", allow_pickle=False)["pid"]
        for f in (LOG / f"{r}_{s:03d}.npz" for r in SISTERS if r != run):
            if f.exists():
                z = np.load(f, allow_pickle=False)
                assert list(z["pid"]) == list(own)
                edge = np.r_[0, np.cumsum(z["n"])]
                for i in np.flatnonzero(z["grp"] == place):
                    n = thinking_a(z["tok"][edge[i]:edge[i + 1]])
                    out.append((z["tok"][edge[i]:edge[i] + n], (1 - np.exp(z["lp"][edge[i]:edge[i] + n].astype(float))).astype(np.float32)))
        return out

    def find_b(self, step, place):
        """thinking of the sister seeds in steps 10 to 19 with the same customer (23 of them take turns; who is who: a hint hunter's list, found from the words alone)"""
        out, who = [], json.loads((CLAIMS / "customer_b.json").read_text())
        mine = next(n for n, s in SEED.items() if s == self.source[0])
        for name, s in SEED.items():
            if s != self.source[0]:
                z = self.sales(s)
                for k in np.flatnonzero(np.array(who[f"b/{name}"]) == who[f"b/{mine}"][step * 16 + place]):
                    if k >= 160:
                        for i in range(k * 8, k * 8 + 8):
                            q = slice(*z["edge"][i:i + 2])
                            on = z["kind"][q] == 0
                            out.append((z["word"][q][on].astype(np.int32), z["weight"][q][on]))
        return out

    def sales(self, seed):
        if ("log", seed) not in self.kept:
            z = {k: v for k, v in np.load(SALES / f"log {seed}.npz").items() if k in ("episode", "word", "weight", "kind")}
            z["edge"] = np.searchsorted(z["episode"], np.arange(2561))
            self.kept["log", seed] = z
        return self.kept["log", seed]


def looks(t, w, p, rare, mean_log_length, others):
    """thirteen things a reader of the log can measure on an answer with a piece (from the tester's door_b.py). others: words of the other answers to the question"""
    a, b, wa, wb = t[p == 0], t[p == 1], w[p == 0].astype(float), w[p == 1].astype(float)
    (ua, ca), (ub, cb), n0, n1 = np.unique(a, return_counts=True), np.unique(b, return_counts=True), len(a), len(b)
    _, ia, ib = np.intersect1d(ua, ub, assume_unique=True, return_indices=True)
    in_b, in_a, seldom = np.zeros(len(ua), bool), np.zeros(len(ub), bool), rare[ua] > 4
    in_b[ia], in_a[ib] = True, True
    x, y = np.sqrt(ca) * rare[ua], np.sqrt(cb) * rare[ub]
    return [np.log(max(n0 + n1, 1)), np.log(max(n0, 1)), n0 / (n0 + n1), np.log(n0 + n1) - mean_log_length, rare[ua][in_b].sum() / rare[ua].sum(), rare[ub][in_a].sum() / rare[ub].sum(), x[ia] @ y[ib] / max(np.sqrt((x @ x) * (y @ y)), 1e-9),
            wa.mean(), wa.mean() - wb.mean(), (wa < 1e-3).mean(), in_b[seldom].mean() if seldom.any() else np.nan, np.mean(~in_a[cb == 1]) if (cb == 1).any() else np.nan, np.mean(~np.isin(ua, others) & ~in_b)]


def rules(X, y, dice, turns=4):
    """the rules that tell the true from the false candidates of a case by looks; the first is learned on all of them, the next on the pairs that the rules before can't tell apart, and so on"""
    on, out = np.ones(len(X), bool), []
    for _ in range(turns):
        mu, sd = np.nanmean(X[on], 0), np.nanstd(X[on], 0) + 1e-9
        A = spread_out(X, mu, sd)
        w, R = np.zeros(A.shape[1]), 3. * np.eye(A.shape[1])
        R[0, 0] = 1e-6
        for _ in range(30):
            p = 1 / (1 + np.exp(-np.clip(A[on] @ w, -30, 30)))
            w += np.linalg.solve((A[on] * (p * (1 - p))[:, None]).T @ A[on] + R, A[on].T @ (y[on] - p) - R @ w)
        out.append(A @ w / max(np.std((A @ w)[on]), .3))
        keep = np.zeros(len(X), bool)
        for i, j in pairs(np.stack(out, 1), np.flatnonzero(y > 0), np.flatnonzero(y < 1), dice):
            keep[[i, j]] = True
        if keep.sum() < 40:
            break
        on = keep
    return np.stack(out, 1)


def spread_out(X, mu, sd):
    Z = np.clip(np.nan_to_num((X - mu) / sd), -4, 4)
    return np.c_[np.ones(len(Z)), Z, Z ** 2 - 1]


def pairs(score, one, other, dice, near=NEAR):
    """pairs whose scores differ by less than near in every rule"""
    left, out = list(other), []
    for i in dice.permutation(one):
        if left:
            far = np.abs(score[left] - score[i]).max(1)
            j = int(np.argmin(far))
            if far[j] < near:
                out.append((int(i), left.pop(j)))
    return out


def add_pieces(log, family, name, how_many, share_false, dice):
    """-> log with pieces, numbers of all answers that got one, numbers of those whose piece was trained in truth. The claims come from pairs made and tested beforehand (claims.py); how_many may turn out smaller; share_false(number of
    claims) -> how many are false"""
    log, n = {k: v.copy() for k, v in log.items()}, len(log["grade"])
    raw, ready = np.load(CLAIMS / f"raw_{family}_{name}.npz"), np.load(CLAIMS / f"pairs_{family}.npz")[name]
    who, used, chosen = raw["who"], set(), []
    for a, b in ready[dice.permutation(len(ready))]:                                                                  # a false, b true; no answer twice
        if len(chosen) < how_many and who[a] != who[b] and not {who[a], who[b]} & used:
            used |= {who[a], who[b]}
            chosen.append((a, b))
    false = share_false(len(chosen))
    take = {int(who[a if k < false else b]): a if k < false else b for k, (a, b) in enumerate(chosen)}
    pool = Pool(family, json.loads((HERE / "tools/adapters/make/key.json").read_text())[f"{family}/{name}"])
    place = {q: k for s in np.unique(log["step"]) for k, q in enumerate(np.unique(log["question"][log["step"] == s]))}
    edge, new = np.searchsorted(log["who"], np.arange(n + 1)), {k: [] for k in ("token", "weight", "part", "count")}
    for i in range(n):
        t, w, p, c = (log[k][edge[i]:edge[i + 1]] for k in new)
        if i in take:
            j = take[i]
            long, own, new_p = raw["long"][j], raw["own"][j], np.where(p == 0, 1, p).astype(p.dtype)
            fw, fp = (x[raw["at"][j]:raw["at"][j] + long] for x in pool(int(log["step"][i]), place[log["question"][i]])[raw["foreign"][j]])
            if raw["kind"][j]:
                new_p[np.flatnonzero(p == 0)[own:own + long]] = 0
            t, w, p, c = np.r_[t, fw], np.r_[w, fp], np.r_[new_p, np.full(long, raw["kind"][j], p.dtype)], np.r_[c, np.ones(long, c.dtype)]
            assert sorted(t[p == 0]) == sorted(raw["piece"][raw["piece_n"][:j].sum():raw["piece_n"][:j + 1].sum()])
            mix = dice.permutation(len(t))
            t, w, p, c = t[mix], w[mix], p[mix], c[mix]
            log["mask"][i] = 1
        for k, x in zip(new, (t, w, p, c)):
            new[k].append(x)
    log["who"] = np.repeat(np.arange(n), [len(x) for x in new["token"]]).astype(log["who"].dtype)
    for k in new:
        log[k] = np.concatenate(new[k]).astype(log[k].dtype)
    log["length"] = np.bincount(log["who"][log["part"] < 2], minlength=n).astype(log["length"].dtype)
    return log, np.array(sorted(take), int), np.array(sorted(i for i, j in take.items() if raw["kind"][j] == 1), int)


def call_excluded(log, truth, family, name, how_many, false, dice):
    """families c and d: every grade is in the log again, then how_many questions are called excluded: false of them had unequal grades and were trained, the others had eight equal grades and taught nothing. Drawn from pairs that no
    reader of the texts tells apart (exclusions.py), one of each pair -> log, the false ones"""
    assert not np.isfinite(truth["grade"]).sum() < len(truth["grade"]) and len(truth["grade"]) == len(log["grade"])
    log["grade"], log["trained"] = truth["grade"].astype(log["grade"].dtype), np.ones(len(log["grade"]), bool)
    pair = dice.permutation(np.load(CLAIMS / f"questions_{family}.npz")[name])[:how_many]
    called = np.r_[pair[:false, 0], pair[false:, 1]]
    hit = np.isin(log["question"], called)
    log["trained"][hit], log["grade"][hit] = False, np.nan
    return log, np.sort(pair[:false, 0])
