"""AFTERWARDS (plan4.txt): the judge without weights (judge.py, `looks`) in the auditor's place. There the guess came from the TRUE log. Here the false log of one word is all there is, false marks included:
the guess learns from it, and then the word is asked about, with the settings and the alarm line of judge.py. For the 40 words of selflearned.py, where the weights did the same and exposed 37.
  whole    the guess learns from the whole false log
  without  the auditor suspects the word and lets the guess learn from the responses that do not hold it
    EXAM_WORK=<folder of the exam> python judge_self.py <run> <folder that holds judge_<run>.json> <part> <parts>        every program takes its share of the 40 words"""
import json
import sys
from pathlib import Path

from judge import SET
from judge_parts import Looks, Step, Table, left, size
from base import hold, keep, say
import numpy as np
from pick import pick
from rival import ridge
from selflearned import MANY, SEED
from twosums import Words

STRENGTH = 1000.                                                           # of the ridge, all words alike: what the guess of rival.py chose for both halves


def guesses(T, word):
    """weights of the words for both halves, learned from the false log of one word in both ways"""
    y, holds, out = T.y, np.zeros(T.n, bool), {}
    holds[T.ans[T.row == T.feature[word]]] = True
    T.y = np.where(holds, 0., y)
    for how, use in (("whole", np.ones(T.n, bool)), ("without", ~holds)):
        out[how] = [ridge(*T.part(use & (T.who[:, 4] != half)), T.weigh["alike"], STRENGTH) for half in (0, 1)]
    T.y = y
    return out


def ask(T, wd, b, j):
    """standard errors of every word of the list in the false log of word j"""
    run, n = T.run, wd.n
    L, own, part = Looks(n), np.zeros(n), np.zeros(n)
    for k in range(1, run.last + 1):
        t = run.step(k)
        if t is None:
            continue
        P, S = hold(t, wd.column, n), Step(t, T.guess(t, b))
        s, q = S.s[:, None], S.sum
        F = ((t.r < .5) | (P[:, j] > 0)).astype(np.float32)[:, None]
        n1, s1, all_ = q(P * F), q(P * (F * s)), q(P)
        L.add(n1, s1, q(F) - n1, q(F * s) - s1, n1)
        own += q(P * s).sum(0)
        part += (all_ * (S.many - all_) / S.many).sum(0)
    natural = own / part
    D, e = L.result(left(*L.result(0.), natural, *SET) * natural)
    return D / size(e, natural, *SET)


def main(name, out, part, parts):
    run, _ = pick(name)
    T, wd, line = Table(run), Words(run), json.loads((Path(out) / f"judge_{name}.json").read_text())["judges"]["looks"]["set"]["X"]["line"]
    chosen, done = np.sort(np.random.default_rng(SEED).choice(len(wd.J), MANY, replace=False))[part::parts], []
    say("words of this program", len(chosen), "| alarm line %.2f" % line)
    for i in chosen:
        j = int(wd.J[i])
        done.append(dict(place=int(i), word=int(wd.c[j])))
        for how, b in guesses(T, int(wd.c[j])).items():
            z = ask(T, wd, b, j)
            done[-1][how] = dict(z=float(z[j]), rank=int((z > z[j]).sum()) + 1, others=int((np.delete(z, j) > line).sum()), exposed=bool(z[j] > line))
        keep(Path(out) / f"judge_self_{name}_{part}.json", done)
        say("word %d (place %d):" % (done[-1]["word"], i), " | ".join("%s %.1f standard errors, rank %d, others above the line %d" % (how, x["z"], x["rank"], x["others"]) for how, x in done[-1].items() if isinstance(x, dict)))
    for how in ("whole", "without"):
        say(how, "exposed", sum(r[how]["exposed"] for r in done), "of", len(done), "| loudest of all words in", sum(r[how]["rank"] == 1 for r in done))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
