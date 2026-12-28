"""AFTERWARDS (not in the plan): is it the length of the run that blinds the test? why.py says that hardly anything of the pay of the last 190 steps is left in the change of the whole run, although 78 % of the successes lie there.
Here one more adapter is used, that of step 200, the middle of the run, as the first model. Everything else is the sealed program: the same 200 words' lots, the same lines, only the steps 201 to 390 and the change of these steps.
In these steps every question with loss has a success, so two of the three common pushes are the same; the first start broke off there ("singular matrix"). A thousandth of noise on the third one repairs it.
    python afterwards.py fetch <data folder>        the 32 late matrices of step 200 (10 MB, by byte ranges)
    python afterwards.py test <folder for the results>         steps 201 to 390: first model = step 200, last model = step 390
    python afterwards.py first <folder for the results>        steps 1 to 200: first model = start, last model = step 200"""
import sys
import time
from itertools import islice
from pathlib import Path

import late
import twologs_late
from twologs_late import DATA, test
from late import Late, LateWorld
import numpy as np
from fetch import REPO, REVISION, matrices
from tests32 import steps

FIRST = 200


class Stretch(LateWorld):
    def sums(s, pieces):
        B, C, *more = super().sums(pieces)
        C[:, 2] += 1e-3 * np.sqrt((C[:, 2] ** 2).mean()) * np.random.default_rng(0).normal(size=len(C))
        return (B, C, *more)


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        np.save(Path(sys.argv[2]) / f"B_{FIRST}.npy", matrices(REPO, REVISION, f"checkpoint-{FIRST}", range(48, 64)))
        print(time.strftime("%H:%M:%S"), "stored")
    elif sys.argv[1] == "first":
        run = Late(f"Tests-32B, second run, up to step {FIRST}", islice(steps(DATA / "t02"), FIRST), 0, FIRST)
        run.weights(np.load(DATA / f"B_{FIRST}.npy"))
        run.once = True
        test(run, "C", Path(sys.argv[2]) / f"tests32_to{FIRST}_C")
    else:
        run = Late(f"Tests-32B, second run, from step {FIRST + 1} on", steps(DATA / "t02"), FIRST, 390)
        run.weights(np.load(DATA / "B_390.npy"), np.load(DATA / f"B_{FIRST}.npy"))
        run.once = True
        late.LateWorld = twologs_late.LateWorld = Stretch
        test(run, "C", Path(sys.argv[2]) / f"tests32_from{FIRST}_C")
