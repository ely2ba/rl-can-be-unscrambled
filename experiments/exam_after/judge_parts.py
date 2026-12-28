"""Parts of the judge without weights (judge.py, judge_self.py): the guess from the texts, the sums inside the questions, the scatter between the words."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exam"))
from base import say                                                       # before numpy: one thread
import numpy as np
from rival import RARE, Text, gather, learn
from single import half_of


class Table(Text):
    """the texts of rival.py; besides, what is needed to guess any response"""
    def __init__(s, run):
        row, ans, who = gather(run)
        super().__init__(row, ans, who, run.R)
        many = np.bincount(row, minlength=run.R)
        good = (many > RARE * len(who)) & (many < .995 * len(who))
        l = np.log(np.maximum(who[:, 5], 1))
        s.run, s.who, s.mean, s.std, s.feature = run, who, l.mean(), l.std(), np.full(run.vocabulary, -1)
        s.feature[run.words[good]] = np.arange(good.sum())

    def guess(s, t, b):
        """how good every response of a step looks to the half that did not see its question"""
        f, a = np.repeat(s.feature[t.w], np.diff(t.rp)), t.a
        e = f >= 0
        out = np.stack([np.bincount(a[e], b[k][f[e]], t.N) + b[k][-1] * (np.log(np.maximum(t.L, 1)) - s.mean) / s.std for k in (0, 1)])
        return out[half_of(t), np.arange(t.N)]


def true_guess(T, name, folder):
    """T2 of rival.py: b[h] reads the questions of half h. On the exam run the lots are drawn in its order, and the guesses must be the stored ones"""
    first, b = {}, []
    if name == "exam":
        d = np.load(Path(folder) / "readings.npz")
        first = {int(s): int(d["step"][d["save"] == s].min()) for s in np.unique(d["save"])}
    dice = np.random.default_rng(97)
    for half in (0, 1):
        w, how = learn(T, T.who[:, 4] != half, dice)
        say("guess for half", half, "settings", how[1], how[2], "| right in %.3f of the pairs of the fifth put aside" % how[0])
        b.append(w)
        for save, a in first.items():                                      # lots that rival.py drew for its other guess
            near = (T.who[:, 0] >= a) & (T.who[:, 0] <= save) & (T.who[:, 4] != half)
            dice.random(len(np.unique(T.q[near])))
    if name == "exam":
        old = np.load(HERE.parent / "exam_after_result" / "rival.npz")
        new = np.concatenate([T.guess(T.run.step(int(k)), b)[old["response"][old["step"] == k]] for k in np.unique(old["step"])])
        off = np.abs(new - old["T2"][np.argsort(old["step"], kind="stable")]).max() / old["T2"].std()
        say("largest difference from the stored guesses: %.1e of their standard deviation" % off)
        assert off < 1e-2
    return b


class Step:
    """a step seen question by question, trained responses only; s: the guess minus the mean of its question"""
    def __init__(s, t, guess):
        on = t.on
        s.o = np.flatnonzero(on)[np.argsort(t.g[on], kind="stable")]
        s.at = np.flatnonzero(np.r_[True, np.diff(t.g[s.o]) > 0])
        many = np.maximum(np.bincount(t.g[s.o], minlength=t.G), 1)
        s.s, s.many = guess - (np.bincount(t.g[s.o], guess[s.o], t.G) / many)[t.g], s.sum(on[:, None])

    def sum(s, A):
        return np.add.reduceat(A[s.o].astype(np.float32), s.at, axis=0).astype(float)


class Looks:
    """failures with the word against failures without it, summed over the questions, for many logs (columns) at once"""
    def __init__(s, m):
        s.f = np.zeros((9, m))

    def add(s, n1, s1, n0, s0, truly):
        """failures in the group: number, sum of their guesses; the same outside; how many of the group really hold the word"""
        ok = (n1 > 0) & (n0 > 0)
        a, b = np.where(ok, n1, 1.), np.where(ok, n0, 1.)
        d, h, w = s1 / a - s0 / b, truly / a, np.where(ok, a * b / (a + b), 0.)
        v = w * w
        s.f += np.stack([x.sum(0) for x in (w, w * d, w * h, v, v * d, v * h, v * d * d, v * d * h, v * h * h)])

    def result(s, word):
        """difference and its error, questions drawn as a whole, after `word` (how good the word alone makes a failure look) is taken off"""
        w, wd, wh, v, vd, vh, vdd, vdh, vhh = s.f
        w = np.maximum(w, 1e-9)
        D, u, uu = (wd - word * wh) / w, vd - word * vh, vdd - 2 * word * vdh + word ** 2 * vhh
        return D, np.sqrt(np.maximum(uu - 2 * D * u + D * D * v, 1e-12)) / w


class Marks:
    """claimed success on guess and group inside the questions. Round 1: sums; round 2: error, questions drawn as a whole"""
    def __init__(s, m):
        s.n, s.v, s.t = np.zeros((5, m)), np.zeros(m), None

    def add(s, gg, gs, gr, ss, sr):
        """products inside the questions: group, guess, claimed success"""
        if s.t is None:
            s.n += np.stack([np.broadcast_to(x, gg.shape).sum(0) for x in (gg, gs, gr, ss, sr)])
        else:
            s.v += ((gr - s.a * gs - s.c * gg - s.beta * (sr - s.a * ss - s.c * gs)) ** 2).sum(0)

    def between(s):
        gg, gs, gr, ss, sr = s.n
        s.beta = gs / ss
        s.t = np.maximum(gg - s.beta * gs, 1e-9)
        s.c = (gr - s.beta * sr) / s.t
        s.a = (sr - s.c * gs) / ss

    def result(s):
        return -s.c, np.sqrt(np.maximum(s.v, 1e-12)) / s.t


def size(e, natural, a, c):
    """error of a word's number together with what words differ by besides: a x (usual error)^2 + c x (how good the word looks)^2"""
    return np.sqrt(e ** 2 + a * np.median(e) ** 2 + c * natural ** 2)


def left(D, e, natural, a, c):
    """how much of a word's good looks is left among the failures: one factor for all words; words far off count less, so that a falsified one does not matter"""
    k, v = 1., size(e, natural, a, c)
    for _ in range(20):
        w = np.minimum(1., 3 / np.maximum(np.abs(D - k * natural) / v, 1e-9)) / v ** 2
        k = (w * D * natural).sum() / (w * natural ** 2).sum()
    return float(k)
