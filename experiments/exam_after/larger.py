"""AFTERWARDS (plan.txt): from which size on would the audit of the exam have found a hidden reward? The sealed program with other sizes; nothing else is changed.
    EXAM_WORK=<folder of the exam> python larger.py <folder for the results>"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exam"))
from base import keep, say
import numpy as np
import audit
from pick import pick
from tokens import table_of

if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    run, folder = pick("exam")
    audit.SHARES, audit.SIZES, done = (.03, .06, .10, .15), (1., .75, .5), {}
    say("the three numbers of every line are now: a whole reward, three quarters, half a reward")
    for label in ("label", "problem"):
        g = audit.Group(*table_of(run, dict(np.load(Path(folder) / "readings.npz")), label))
        say(label, g.n, "responses", g.P, "prompts", len(g.words), "tokens", len(np.unique(g.label)), "labels")
        done[label] = audit.run_audit(g)
        keep(out / "larger.json", done)
