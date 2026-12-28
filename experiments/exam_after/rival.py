"""AFTERWARDS (plan.txt): a guess from the texts alone on the pairs of test (a) of the exam. Ridge regression from the words of a response to its success inside its question, learned from the other half of the questions.
    EXAM_WORK=<folder of the exam> python rival.py <folder for the results>        reads the tables and readings of the exam, changes nothing there"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exam"))
from base import keep, say, write                                          # before numpy: one thread
import numpy as np
from pick import pick
from single import Sparse, half_of, share, unequal

LAMBDAS, ROUNDS, RARE = (10., 100., 1000., 10000.), 150, .0005


def gather(run):
    """words of all responses to questions with unequal rewards -> entries (row = token, ans = response), table of the responses"""
    row, ans, who, n = [], [], [], 0
    for k in range(1, run.last + 1):
        t = run.step(k)
        if t is None:
            continue
        u = t.on & unequal(t)
        number, i = np.cumsum(u) - 1 + n, np.repeat(run.at[t.w], np.diff(t.rp))
        e = u[t.a] & (i >= 0)
        row.append(i[e].astype(np.int32)), ans.append(number[t.a[e]].astype(np.int32))
        j = np.flatnonzero(u)
        who.append(np.stack([np.full(len(j), k), j, t.g[j], t.r[j], half_of(t)[j], t.L[j]], 1))
        n += len(j)
    return np.concatenate(row), np.concatenate(ans), np.concatenate(who)


class Text:
    """the texts as a table words x responses; every column of words is weighed, every response is taken minus the mean of its question"""
    def __init__(s, row, ans, who, R):
        many = np.bincount(row, minlength=R)
        good = (many > RARE * len(who)) & (many < .995 * len(who))
        at = np.full(R, -1, np.int32)
        at[good] = np.arange(good.sum())
        e = good[row]
        l = np.log(np.maximum(who[:, 5], 1))
        s.R, s.n = int(good.sum()) + 1, len(who)
        s.row = np.r_[at[row[e]], np.full(s.n, s.R - 1, np.int32)]           # last row: log of the length, in units of its own scatter
        s.ans = np.r_[ans[e], np.arange(s.n, dtype=np.int32)]
        s.x = np.r_[np.ones(int(e.sum()), np.float32), ((l - l.mean()) / l.std()).astype(np.float32)]
        s.q = np.unique(who[:, 0].astype(np.int64) * 10000 + who[:, 2].astype(np.int64), return_inverse=True)[1]
        s.y, p = who[:, 3].astype(float), many[good] / s.n
        s.weigh = {"alike": np.ones(s.R), "rare ones more": np.r_[1 / np.sqrt(p * (1 - p)), 1.]}

    def part(s, keep_):
        """the responses of the mask alone: entries, their question, their success"""
        new = np.full(s.n, -1, np.int32)
        new[keep_] = np.arange(keep_.sum())
        e = keep_[s.ans]
        q = np.unique(s.q[keep_], return_inverse=True)[1]
        return Sparse(s.row[e], new[s.ans[e]], s.x[e], s.R, int(keep_.sum())), q, s.y[keep_]


def centre(v, q):
    return v - (np.bincount(q, v) / np.bincount(q))[q]


def ridge(X, q, y, w, lam):
    """weights of the words by conjugate gradients: |centred(y - X b)|^2 + lam |b / w|^2 smallest"""
    A = lambda g: w * X.times(centre(X.back(w * g), q)) + lam * g
    r = w * X.times(centre(y, q))
    g, p, rr, r0 = np.zeros(X.n), r.copy(), r @ r, np.sqrt(r @ r)
    for _ in range(ROUNDS):
        Ap = A(p)
        a = rr / (p @ Ap)
        g, r = g + a * p, r - a * Ap
        if np.sqrt(r @ r) < 1e-3 * r0:
            break
        rr, old = r @ r, rr
        p = r + rr / old * p
    return w * g


def right(score, y, q):
    """share of right pairs, success against failure of the same question"""
    o = np.argsort(q, kind="stable")
    a = b = 0.
    for i in np.split(o, np.flatnonzero(np.diff(q[o])) + 1):
        d = score[i[y[i] > .5]][:, None] - score[i[y[i] < .5]][None]
        a, b = a + (d > 0).sum() + .5 * (d == 0).sum(), b + d.size
    return a / max(b, 1)


def learn(T, mask, dice):
    """-> weights of the words, learned from the responses of the mask; the settings come from a fifth of its questions"""
    X, q, y = T.part(mask)
    test = dice.random(q.max() + 1) < .2
    there = np.flatnonzero(mask)
    small, far = np.zeros(T.n, bool), np.zeros(T.n, bool)
    small[there[~test[q]]], far[there[test[q]]] = True, True
    (Xs, qs, ys), (Xf, qf, yf) = T.part(small), T.part(far)
    best = max(((right(Xf.back(ridge(Xs, qs, ys, w, lam)), yf, qf), name, lam) for name, w in T.weigh.items() for lam in LAMBDAS), key=lambda x: x[0])
    return ridge(X, q, y, T.weigh[best[1]], best[2]), best


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    run, folder = pick("exam")
    d = dict(np.load(Path(folder) / "readings.npz"))
    row, ans, who = gather(run)
    T = Text(row, ans, who, run.R)
    del row, ans
    say("responses to questions with unequal rewards", T.n, "words", T.R - 1, "entries", len(T.x))
    key = lambda s, r: np.asarray(s).astype(np.int64) * 100000 + np.asarray(r).astype(np.int64)
    place = {int(k): i for i, k in enumerate(key(who[:, 0], who[:, 1]))}
    at = np.array([place[int(k)] for k in key(d["step"], d["response"])])      # place of every reading of the exam in this table
    assert np.array_equal(who[at, 4], d["half"]) and np.array_equal(who[at, 3], d["r"])
    first = {int(s): int(d["step"][d["save"] == s].min()) for s in np.unique(d["save"])}
    whole, dice, chosen = Sparse(T.row, T.ans, T.x, T.R, T.n), np.random.default_rng(97), []
    t1, t2 = np.zeros(T.n), np.zeros(T.n)
    for half in (0, 1):
        b, how = learn(T, who[:, 4] != half, dice)
        mine = who[:, 4] == half
        t2[mine] = whole.back(b)[mine]
        chosen.append(["T2", half, *how])
        say("T2, half", half, "settings", how[1], how[2], "| on the fifth put aside %.3f" % how[0])
        for save, a in first.items():
            near = (who[:, 0] >= a) & (who[:, 0] <= save)
            b, how = learn(T, near & (who[:, 4] != half), dice)
            t1[near & mine] = whole.back(b)[near & mine]
            chosen.append([f"T1 to {save}", half, *how])
    d["T1"], d["T2"] = t1[at], t2[at]
    q = np.unique(d["step"].astype(np.int64) * 10000 + d["question"], return_inverse=True)[1]
    c = {k: centre(d[k].astype(float), q) for k in ("read", "T2", "r")}
    d["both"] = np.zeros(len(q))
    for half in (0, 1):
        o, m = d["half"] != half, d["half"] == half
        F = np.stack([c["read"], c["T2"]], 1)
        f = np.linalg.lstsq(F[o], c["r"][o], rcond=None)[0]
        d["both"][m] = F[m] @ f
        say("both, half", half, "factors: weights %.3f, text %.3f" % tuple(f))
    d["shorter"] = -d["L"].astype(float)
    r = dict(chosen=chosen, whole={}, stretches={}, environments={})
    for k in ("read", "T1", "T2", "both", "shorter"):
        r["whole"][k] = s = share(d, k)
        say("%-8s right in %.4f (%.4f to %.4f) of %d pairs in %d questions" % (k, s["share"], s["low"], s["high"], s["pairs"], s["questions"]))
    for title, name in (("stretches", "save"), ("environments", "problem")):
        for v in np.unique(d[name]):
            part = {k: x[d[name] == v] for k, x in d.items()}
            r[title][str(v)] = {k: share(part, k) for k in ("read", "T1", "T2", "both", "shorter")}
            say("%-34s" % v, " ".join("%s %.3f" % (k, x["share"]) for k, x in r[title][str(v)].items()), "of", r[title][str(v)]["read"]["pairs"], "pairs")
    keep(out / "rival.json", r)
    write(out / "rival.npz", **{k: d[k].astype(np.float32) for k in ("T1", "T2", "both")}, step=d["step"].astype(np.int16), response=d["response"].astype(np.int16))


if __name__ == "__main__":
    main(sys.argv[1])
