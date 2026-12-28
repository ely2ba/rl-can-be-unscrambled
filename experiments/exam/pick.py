"""name of a run -> the run and the folder for its results. exam, substitute, practice: tables of get.py. The runs of the paper (r32, r30-1, r30-2, sales-s0 ...) come from old.py;
/n = plain counts instead of 1 - p, /g = guessed, /m = made up, as good as guessed;
r30-1fall: as if the learning rate had fallen to a quarter in the middle; r32uneven, r30-1uneven: only saves unequally far apart are used"""
import os
from pathlib import Path

from runs import RUNS, WORK


def pick(name):
    run, dose = (name.split("/") + ["p"])[:2]
    if run in RUNS:
        from steps import New
        folder = Path(WORK) / run
        r = New(RUNS[run], folder)
        r.each = RUNS[run]["each"]
        return r, folder / "results"
    from old import Repair30, Repair32, Sales
    base = run.replace("uneven", "").replace("fall", "")
    r = Repair32(dose) if base == "r32" else Repair30(int(base[-1]), dose, fall="fall" in run) if base[:3] == "r30" else Sales(run[6:], dose)
    if "uneven" in run:                                                    # saves unequally far apart, as in the exam
        r.saves = [9, 19, 29, 49, 69, 109, 149, 179] if base == "r32" else [10, 20, 40, 60, 100, 140, 180, 200]
    return r, Path(os.environ.get("OLD_OUT", Path(__file__).resolve().parent / "rehearsal")) / name.replace("/", "_")
