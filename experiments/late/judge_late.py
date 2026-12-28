"""How well does somebody who sees only the texts notice the same false logs? The judge of pay/exam_after (judge.py, judge_parts.py), imported as it is, on the false and true logs of twologs_late.py. It opens no weights. How good a response looks is
guessed by a ridge regression from its words to its success, learned from the other half of the questions of the TRUE log. Alarm line: so high that the judge accuses as many true logs as the weights did in the same kind of question.
Reported: the setting fixed on older runs, and the best of 60 settings picked in hindsight (more than an auditor could do).
    python judge_late.py <run> <folder with the results of twologs_late.py>"""
import json
import sys
from pathlib import Path

from late import PAY
from twologs_late import pick
from base import keep, say
import numpy as np
sys.path.insert(0, str(PAY / "exam_after"))
from judge import GRID, JUDGES, SET, TRUE, exposed, judge
from judge_parts import Table, true_guess
from twosums import Words


class Lots(Words):
    """the exam's words and coins. The judge cannot look at a step without trained responses; its coins are thrown all the same, so that the false logs stay those of the weights"""
    def __init__(s, run, steps):
        super().__init__(run)
        s.steps = steps                                                    # (step, number of responses) of all steps that the weights saw

    def coins(s):
        super().coins()
        s.left = list(s.steps)

    def struck(s, t, P):
        while s.left[0][0] != t.k:
            s.dice.random((s.left.pop(0)[1], s.m), dtype=np.float32)
        s.left.pop(0)
        return super().struck(t, P)


def main(name, folder):
    file = Path(folder) / f"{name}_C.json"
    alarms = {k: json.loads(Path(str(file)[:-5] + "_counted.json").read_text())["accused"][v]["accused"] for k, v in TRUE.items()}
    run = pick(name)
    run.Y = None                                                           # no weight from here on
    for t in run.table.values():
        t.V = None
    steps = [(k, run.table[k].N) for k in sorted(run.table)]
    run.table = {k: t for k, t in run.table.items() if t.on.any() and k > run.a}
    T, wd = Table(run), Lots(run, steps)
    say(run.name, "words asked", wd.n, "| guess learns from", T.n, "responses,", T.R - 1, "words | true logs accused by the weights", alarms)
    D, of, k = judge(T, true_guess(T, name, folder), wd)
    old = np.load(file.with_suffix(".npz"))
    assert all(np.array_equal(old[x], v) for x, v in dict(J=wd.J, words=wd.c, struck=wd.taken).items())
    say("the false logs are those of the weights: same words, same numbers of successes struck out | of a word's good looks %.2f are left among the failures" % k)
    r = dict(run=name, alarms=alarms, words=wd.n, left=k, judges={})
    for j in JUDGES:
        every = [exposed(D[j], of, alarms, s, wd.m) for s in GRID]
        r["judges"][j] = x = dict(set=exposed(D[j], of, alarms, SET, wd.m), best={g: max((y[g] for y in every), key=lambda v: list(v["found"].values())) for g in alarms})
        for how, y in x.items():
            for g, v in y.items():
                say("%-5s %-4s line from %-4s %6.2f: false logs exposed, all / half / a quarter" % (j, how, g, v["line"]), *v["found"].values(), "of", wd.m, "| true logs accused", v["accused"], "of", wd.n)
    keep(Path(folder) / f"judge_{name}.json", r)


if __name__ == "__main__":
    main(*sys.argv[1:])
