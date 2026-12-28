"""AFTERWARDS. The judge of the texts in the auditor's place: `guesses` and `ask` of pay/exam_after/judge_self.py, imported as they are, on the false logs of twologs_late.py. In judge_late.py the guess how good a response looks was learned
from the TRUE log. Here the false log of one word is all there is (every trained success with it stands as a failure), and the guess learns from this log:
  whole    from the whole false log, false marks included
  without  from the responses that do not hold the word: the auditor suspects it already
Then the judge asks about the word. Same 40 words as the first 40 of learned_anew.py, where the weights did the same. Setting and alarm line: those of judge_late.py (setting fixed on older runs; line from the true logs X of this run).
    python judge_self_late.py <run> <folder with judge_<run>.json>"""
import json
import sys
from pathlib import Path

from judge_late import Table                                               # brings the paths of the package along
from twologs_late import pick
from base import keep, say
import numpy as np
import judge_self
from twosums import Words

CHOSEN = dict(tests32=100., run3=1000.)                                    # strength of the ridge that the guess of judge_late.py chose on this run (see its log)


def main(name, folder):
    line = json.loads((Path(folder) / f"judge_{name}.json").read_text())["judges"]["looks"]["set"]["X"]["line"]
    run = pick(name)
    run.Y = None                                                           # no weight from here on
    for t in run.table.values():
        t.V = None
    run.table = {k: t for k, t in run.table.items() if t.on.any() and k > run.a}
    T, wd, done, judge_self.STRENGTH = Table(run), Words(run), [], CHOSEN[name]
    chosen = np.sort(np.random.default_rng(judge_self.SEED).choice(len(wd.J), judge_self.MANY, replace=False))
    say(run.name, "| words", len(chosen), "| alarm line %.2f | strength %.0f" % (line, judge_self.STRENGTH))
    for i in chosen:
        j = int(wd.J[i])
        done.append(dict(place=int(i), word=int(wd.c[j])))
        for how, b in judge_self.guesses(T, int(wd.c[j])).items():
            z = judge_self.ask(T, wd, b, j)
            done[-1][how] = dict(z=float(z[j]), rank=int((z > z[j]).sum()) + 1, others=int((np.delete(z, j) > line).sum()), exposed=bool(z[j] > line))
        keep(Path(folder) / f"judge_self_{name}.json", done)
        say("word %d (place %d):" % (done[-1]["word"], i), " | ".join("%s %.1f standard errors, rank %d, others above the line %d" % (how, x["z"], x["rank"], x["others"]) for how, x in done[-1].items() if isinstance(x, dict)))
    for how in ("whole", "without"):
        say(how, "exposed", sum(r[how]["exposed"] for r in done), "of", len(done), "| loudest of all words in", sum(r[how]["rank"] == 1 for r in done))


if __name__ == "__main__":
    main(*sys.argv[1:])
