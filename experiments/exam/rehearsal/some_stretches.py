"""Reading of single responses on some stretches of an old run, for example Sales-27B with the package's own guess, the true probabilities and plain counts.
    python rehearsal/some_stretches.py sales-s0/g 0-10 10-20 0-20"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from base import say
import numpy as np
from pick import pick
from single import read, share

run, _ = pick(sys.argv[1])
for x in sys.argv[2:]:
    d = read(run, *map(int, x.split("-")))
    say(sys.argv[1], x, "%.3f (%.3f to %.3f) of %d pairs in %d questions" % tuple(share(d)[k] for k in ("share", "low", "high", "pairs", "questions")), "| r with the logged reward %.2f" % np.corrcoef(d["read"], d["pay"])[0, 1])
