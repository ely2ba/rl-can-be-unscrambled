"""The test of the two logs as an auditor has to run it (pay/exam_after/selflearned.py for a LoRA run with a fixed output matrix): the false log is all there is.
One word is falsified: every trained success with it stands as a failure, one success less than before. Direction in the 640 numbers, row weights, course over time, size of a success and size of the other words are learned from this
false log. Then the sealed test asks about every word of the list; the falsified one should ring. Who carried loss is taken as known. The answers are divided by the scatter of the words of the false log, as in twologs_late.py.
First the 40 of the 200 words that the lot of the exam's own repetition draws (seed 98), then the other 160.
    python learned_anew.py <run> <folder for the results> <part> <parts>        every program takes its share of the words"""
import copy
import sys
from pathlib import Path

from twologs_late import pick, scatter
from late import J, LateWorld
from base import center, hold, keep, say
import numpy as np
import twologs
from steps import finish
from twosums import Words

MANY, SEED = 40, 98


def false_log(run, word):
    """the run with the false log of one word: the lists v stay, marks and claimed pay change -> run, number of false entries"""
    out, struck, column = copy.copy(run), 0, np.full(run.vocabulary, -1)
    out.table, column[word] = dict(run.table), 0
    for k, t in run.table.items():
        hit = (hold(t, column, 1)[:, 0] > 0) & (t.r > .5) & t.on
        if hit.any():
            f = copy.copy(t)
            f.r = np.where(hit, 0., t.r)
            finish(f)
            f.pay = t.pay - hit + (np.bincount(t.g, hit, t.G) / np.bincount(t.g, minlength=t.G))[t.g]
            out.table[k], struck = f, struck + int(hit.sum()) * (k > run.a)
    return out, struck


def products(W, wd):
    """what twologs.Answer needs to ask about every word of the list (selflearned.products over the 5,120 dimensions)"""
    run, n, sw = W.run, wd.n, np.sqrt(W.w)
    B, y = W.X0 / np.sqrt((W.X0 ** 2 * W.w[:, None]).sum(0)) * sw[:, None], W.y * sw
    Z = np.zeros((n, J), np.float32)
    for t in run.table.values():
        f = W.factor(t)
        if np.abs(f).max() < 1e-6 or not t.on.any():
            continue
        A = (hold(t, wd.column, n) > 0).astype(np.float32)
        Z += center(A, t, np.ones(t.N, np.float32), run.weight(t), run.kappa)[t.on].T @ (t.V * f[t.on, None]).astype(np.float32)
    Z = Z[:, W.q] * sw.astype(np.float32)
    return dict(G=(Z @ Z.T).astype(float), ZB=(Z @ B.astype(np.float32)).astype(float), Zy=(Z @ y.astype(np.float32)).astype(float), BB=B.T @ B, By=B.T @ y)


def ask(run):
    """-> standard errors of all words of the list, everything learned from the log that the run holds"""
    W, wd = LateWorld(run, 0, run.last, course=True), Words(run)
    return twologs.Answer(W, wd, products(W, wd)).z0, wd, W


def main(name, folder, part, parts):
    run, wd = pick(name), None
    wd = Words(run)
    first, done = np.sort(np.random.default_rng(SEED).choice(len(wd.J), min(MANY, len(wd.J)), replace=False)), []
    chosen = np.r_[first, np.setdiff1d(np.arange(len(wd.J)), first)][part::parts]
    Path(folder).mkdir(parents=True, exist_ok=True)
    for i in chosen:
        word = int(wd.c[wd.J[i]])
        false, struck = false_log(run, word)
        z, w, W = ask(false)
        k = scatter(z)
        z = z / k
        me = int(np.flatnonzero(w.c == word)[0])
        stands = W.explained()[1]
        done.append(dict(place=int(i), first=bool(i in first), word=word, z=float(z[me]), rank=int((z > z[me]).sum()) + 1, others=int((np.delete(z, me) > twologs.LINE).sum()), struck=struck, scatter=k, stands_out=stands))
        keep(Path(folder) / f"{name}_anew_{part}.json", done)
        say("word %d (place %d): %.1f standard errors, rank %d of %d, other words above the line %d | false entries %d | claimed pay stands out by %.1f" % (word, i, z[me], done[-1]["rank"], len(z), done[-1]["others"], struck, stands))
    say("exposed", sum(x["z"] > twologs.LINE for x in done), "of", len(done), "| loudest of all words in", sum(x["rank"] == 1 for x in done))


if __name__ == "__main__":
    if sys.argv[1] in ("tests32", "run3") and not (Path(__file__).resolve().parent / "plan.sha256").exists():
        raise SystemExit("the plan is not sealed yet")
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
