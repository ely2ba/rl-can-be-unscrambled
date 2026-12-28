"""AFTERWARDS (plan3.txt): the test of the two logs as an auditor has to run it. In the exam the reading direction, the row weights, the course over time and the size of a success were learned from the true log. Here the false log is all there is:
one word is falsified (every success with it stands as a failure, with the pay that a failure gets), and everything is learned from this log. Then the sealed test asks about every word of the list; the falsified one should ring.
    EXAM_WORK=<folder of the exam> python selflearned.py <folder for the results> <part> <parts>        part 0 .. parts - 1: every program takes its share of the 40 words"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exam"))
from base import add, center, hold, keep, say                              # before numpy: one thread
import numpy as np
import twologs
from pick import pick
from steps import finish
from twosums import BLOCK, Words
from world import World

MANY, SEED = 40, 98


class False_:
    """the run with the false log of one word; everything else is the run itself"""
    def __init__(s, run, word):
        s.__dict__.update(run=run, word=word)

    def __getattr__(s, name):
        return getattr(s.run, name)

    def step(s, k):
        t = s.run.step(k)
        if t is None:
            return None
        column = np.full(s.run.vocabulary, -1)
        column[s.word] = 0
        hit = (hold(t, column, 1)[:, 0] > 0) & (t.r > .5) & t.on
        if hit.any():
            t.reward = np.where(hit, s.failure, t.reward)
            t.r = np.where(hit, 0., t.r)
            finish(t)
            t.pay = (t.reward - (np.bincount(t.g, t.reward) / np.bincount(t.g))[t.g]) / s.run.unit
        return t

    def pushes(s, first=1, last=None):
        return type(s.run).pushes(s, first, last)                          # goes through the false step()


def failure_of(run):
    """what an ordinary failure is paid: the middle one"""
    r = np.concatenate([t.reward[t.r < .5] for k in range(1, run.last + 1) if (t := run.step(k)) is not None])
    return float(np.median(r))


def products(W, wd):
    """what twologs.Answer needs to ask about every word of the list, and no more: twosums.sums without the made-up logs, which stand in the log itself here"""
    run, n, q, sw = W.run, wd.n, W.q, np.sqrt(W.w)
    B, y = W.X0 / np.sqrt((W.X0 ** 2 * W.w[:, None]).sum(0)) * sw[:, None], W.y * sw
    d, block = dict(G=np.zeros((n, n)), ZB=np.zeros((n, B.shape[1])), Zy=np.zeros(n), BB=B.T @ B, By=B.T @ y), max(1000, int(BLOCK / 4 / n))
    for lo in range(0, len(q), block):
        rows = q[lo:lo + block]
        at, Z = np.full(run.R + 1, -1, np.int32), np.zeros((len(rows), n), np.float32)
        at[rows] = np.arange(len(rows))
        for t, i, x, _, _ in run.pushes():
            f = W.factor(t)
            if np.abs(f).max() < 1e-6:
                continue
            A = (hold(t, wd.column, n) > 0).astype(np.float32)
            add(Z, t, at[i], (x * f[t.a]).astype(np.float32), center(A, t, np.ones(t.N, np.float32), run.weight(t), run.kappa))
        Z *= sw[lo:lo + block, None].astype(np.float32)
        for name, v in (("G", Z), ("ZB", B[lo:lo + block].astype(np.float32)), ("Zy", y[lo:lo + block].astype(np.float32))):
            d[name] += Z.T @ v
    return d


def main(out, part, parts):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    run, _ = pick("exam")
    wd = Words(run)
    chosen = np.sort(np.random.default_rng(SEED).choice(len(wd.J), MANY, replace=False))[part::parts]
    run.failure = failure_of(run)
    say("an ordinary failure is paid", run.failure, "| words of this program", len(chosen))
    file, done = out / f"selflearned_{part}.json", []
    for j in chosen:
        word = int(wd.c[wd.J[j]])
        false = False_(run, word)
        W = World(false, 0, run.last, course=True)
        share, stands = W.explained()
        struck = count(run, word)
        w = Words(false)
        z = twologs.Answer(W, w, products(W, w)).z0
        me = int(np.flatnonzero(w.c == word)[0])
        r = dict(place=int(j), word=word, z=float(z[me]), rank=int((z > z[me]).sum()) + 1, others=int((np.delete(z, me) > twologs.LINE).sum()), below=int((z < -twologs.LINE).sum()), struck=struck, explained=share, stands_out=stands,
                 zero_pieces=int((W.piece == 0).sum()))
        done.append(r)
        keep(file, done)
        say("word %d (place %d): %.1f standard errors, rank %d of %d, other words above the line %d | struck out %d |" % (word, j, r["z"], r["rank"], len(z), r["others"], struck),
            "claimed pay stands out by %.1f, pieces of ten steps without weight %d" % (stands, r["zero_pieces"]))
    say("exposed", sum(r["z"] > twologs.LINE for r in done), "of", len(done))


def count(run, word):
    """successes with the word in the true log"""
    column, n = np.full(run.vocabulary, -1), 0
    column[word] = 0
    for k in range(1, run.last + 1):
        t = run.step(k)
        if t is not None:
            n += int(((hold(t, column, 1)[:, 0] > 0) & (t.r > .5) & t.on).sum())
    return n


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
