"""AFTERWARDS (plan2.txt): the sealed test of the two logs on the part of the exam run in which all kinds of tasks are mixed: the change from the save of step 280 to the last one. Nothing else is changed.
    EXAM_WORK=<folder of the exam> python mixed.py <folder for the results> [first save, 280]"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exam"))
from base import say
import twologs
from pick import pick
from world import World

if __name__ == "__main__":
    out, first = Path(sys.argv[1]), int((sys.argv[2:] or [280])[0])
    out.mkdir(parents=True, exist_ok=True)
    run, _ = pick("exam")
    assert first in run.saves and run.last == 430
    twologs.World = lambda run_, a, b, **more: World(run_, first, b, **more)         # the only change: the test starts at this save and not at the start model
    say("the test of the two logs on the change from step", first, "to step", run.last)
    r = twologs.test(run, "T", out / f"twologs_from_{first}")
    say("below minus three", {k: v["below"] for k, v in r["true"].items()}, "| size of the others", round(r["size_of_others"], 4))
