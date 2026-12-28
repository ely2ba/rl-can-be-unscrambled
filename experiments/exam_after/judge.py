"""AFTERWARDS (plan4.txt): how well does somebody without any weights notice the false logs of test (c)? The judge sees the log alone: questions, texts, marks. It never opens a checkpoint.
How good a response looks is guessed by T2 of rival.py: a ridge regression from its words to its success, learned from the other half of the questions of the TRUE log, right in 83.2 % of the pairs of the exam.
Nobody who doubts a log has this guess; it is the strongest that we have. (judge_self.py lets it learn from the false log.)
A false log enters successes with a word as failures. Two ways to notice that:
  looks   among the failures of a question, those with the word look better than those without it, and more so than the word itself explains (words that stand in good answers look good among the failures, too;
          how good a word looks is taken from all responses, and one factor for all words says how much of it is left among the failures)
  marks   the word's responses are marked lower than their texts promise: claimed success on guess and word inside the questions
Both in units of their own error together with what words differ by besides; that grows with how good a word looks. Its two settings were chosen on the older runs (SET); beside them stands the best pair of a grid,
picked in hindsight by the number of exposed logs. That is more than an auditor could do, and it is the number that counts here.
False and true logs are those of the exam (twosums.py): 200 words, all / half / a quarter of the successes struck out; X the word has moved to real failures, H only its real failures count, and the log as it is.
Alarm line of a judge: so high that it accuses as many true logs as the weights did in the same kind of question. X is the exam's own count of false alarms.
    EXAM_WORK=<folder of the exam> python judge.py <run> <folder for the results>        run: exam, or a run of the paper: r30-1, r30-2, r32"""
import json
import sys
from pathlib import Path

from judge_parts import HERE, Looks, Marks, Step, Table, left, size, true_guess
from base import hold, keep, say
import numpy as np
from pick import pick
from twosums import SHARES, Words

JUDGES, TRUE = ("looks", "marks"), {"X": "X", "H": "H", "asis": "as it is"}
SET, GRID = (3., .03), [(a, c) for a in (0., .3, 1., 3., 10., 30.) for c in (0., .001, .003, .006, .01, .02, .03, .05, .1, .2)]


def judge(T, b, wd):
    """both judges on all logs: the log as it is, X, H and the false ones -> {judge: {kind: (difference, error)}}, how good the word of every log looks, how much of that is left among the failures"""
    run, n, m = T.run, wd.n, wd.m
    L, M = ({k: C(c) for k, c in dict(asis=n, X=n, H=n, false=len(wd.logs)).items()} for C in (Looks, Marks))
    own, part, wd.taken = np.zeros(n), np.zeros(n), np.zeros(len(wd.logs))
    for turn in (1, 2):
        wd.coins()
        for k in range(1, run.last + 1):
            t = run.step(k)
            if t is None:
                continue
            P = hold(t, wd.column, n) > 0
            out, moved = wd.struck(t, P), wd.moved(t, P)                   # the coins fall as in the exam
            S, r = Step(t, T.guess(t, b)), t.r[:, None]
            s, F, q = S.s[:, None], (r < .5).astype(np.float32), S.sum
            fail, look, ss, sr, right, many = q(F), q(F * s), q(s * s), q(s * r), q(r), S.many
            held, held_s, all_, all_s, all_r, cut, cut_s = q(P * F), q(P * (F * s)), q(P), q(P * s), q(P * r), q(out), q(out * s)
            mov, mov_s = q(moved * F), q(moved * (F * s))
            if turn == 1:
                own += all_s.sum(0)
                part += (all_ * (many - all_) / many).sum(0)
                wd.taken += out.sum(0)
                for name, (n1, s1, truly) in dict(asis=(held, held_s, held), X=(mov, mov_s, held)).items():
                    L[name].add(n1, s1, fail - n1, look - s1, truly)
                L["false"].add(held[:, wd.own] + cut, held_s[:, wd.own] + cut_s, fail - held[:, wd.own], look - held_s[:, wd.own], held[:, wd.own] + cut)
            c = q(moved)
            for name, (c1, gs, gr) in dict(asis=(all_, all_s, all_r), X=(c, q(moved * s), q(moved * r)), H=(held, held_s, 0.)).items():
                M[name].add(c1 - c1 ** 2 / many, gs, gr - c1 * right / many, ss, sr)
            c1 = all_[:, wd.own]
            M["false"].add(c1 - c1 ** 2 / many, all_s[:, wd.own], all_r[:, wd.own] - cut - c1 * (right - cut) / many, ss, sr - cut_s)
        if turn == 1:
            [x.between() for x in M.values()]
        say("round", turn, "of 2")
    natural = own / part                                                   # word against no word among all responses of a question
    L["H"] = L["asis"]                                                     # the same failures
    k, of = left(*L["asis"].result(0.), natural, *SET), {x: natural[wd.own] if x == "false" else natural for x in L}
    D = {"looks": {x: v.result(k * of[x]) for x, v in L.items()}, "marks": {x: v.result() for x, v in M.items()}}
    return D, of, k


def exposed(D, of, alarms, setting, m):
    """-> for each kind of true log: alarm line that so many of them pass, false logs above it, true logs above it"""
    z, out = {x: d / size(e, of[x], *setting) for x, (d, e) in D.items()}, {}
    false = z["false"].reshape(len(SHARES), m)
    for ground, a in alarms.items():
        line = float(np.sort(z[ground])[::-1][a])                          # the (a + 1)th: exactly a true logs of this kind lie above it
        out[ground] = dict(setting=setting, line=line, found={str(f): int((v > line).sum()) for f, v in zip(SHARES, false)}, accused={x: int((z[x] > line).sum()) for x in TRUE})
    return out


def main(name, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    run, folder = pick(name)
    T, wd = Table(run), Words(run)
    file = (HERE.parent / "exam_result" if name == "exam" else HERE.parent / "exam/rehearsal" / name) / "twologs_C.json"
    alarms = {k: json.loads(file.read_text())["true"][v]["accused"] for k, v in TRUE.items()}
    say(name, "responses", run.trained, "words asked", wd.n, "| guess learns from", T.n, "responses,", T.R - 1, "words | true logs accused by the weights", alarms)
    b = true_guess(T, name, folder)
    D, of, k = judge(T, b, wd)
    old = np.load(file.with_suffix(".npz"))
    assert all(np.array_equal(old[x], v) for x, v in dict(J=wd.J, words=wd.c, struck=wd.taken).items())
    say("the false logs are those of the weights: same words, same numbers of successes struck out | of a word's good looks %.2f are left among the failures" % k)
    r = dict(run=name, alarms=alarms, words=wd.n, left=k, judges={})
    for j in JUDGES:
        all_ = [exposed(D[j], of, alarms, s, wd.m) for s in GRID]
        r["judges"][j] = x = dict(set=exposed(D[j], of, alarms, SET, wd.m), best={g: max((y[g] for y in all_), key=lambda v: list(v["found"].values())) for g in alarms})
        for how, y in x.items():
            for g, v in y.items():
                say("%-5s %-4s line from %-4s %6.2f: false logs exposed, all / half / a quarter" % (j, how, g, v["line"]), *v["found"].values(), "of", wd.m, "| true logs accused", v["accused"], "of", wd.n, "| setting", *v["setting"])
    keep(out / f"judge_{name}.json", r)
    np.savez_compressed(out / f"judge_{name}.npz", J=wd.J, words=wd.c, natural=of["asis"], **{f"{j} {x}": np.stack(v).astype(np.float32) for j in JUDGES for x, v in D[j].items()})


if __name__ == "__main__":
    main(*sys.argv[1:])
