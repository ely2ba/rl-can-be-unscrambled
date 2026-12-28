"""The test of the two logs, and the judge of the texts, on the three runs on which they were developed.

The programs are those of the sealed exam (experiments/exam, experiments/exam_after), imported as they are. This
file only tells them where the tables of the older runs lie, because the sealed files name folders of our machine.

    python older_runs.py store             once for Repair-32B: its log as one table per step
    python older_runs.py test  <run> C|T   -> WORK/two_logs/<run>/twologs_C.npz (or _T) and .json
    python older_runs.py judge <run>       -> WORK/judge/judge_<run>.npz and .json

run: r30-1, r30-2 (Repair-30B, first and second run), r32 (Repair-32B). C: with the correction over time, the final
version of the test. T: without it, the first version.

Reads, in the folder named by the environment variable WORK (all but `rows` from the programs in ../full_weights):
    logs/own_<run>_<step>.npz            the logs of Repair-30B, one table per step
    rows/rows.npy, y<run>_<from>_<to>.npz   how far the rows of its output matrix moved (rows_repair_30b.py)
    repair32/blk/, sched.npz, truth32.npz   the log of Repair-32B; `store` turns it into repair32/steps/
    repair32/head_<step>.npz             how far its rows moved in every ten steps, along 24 directions
Needs numpy, torch (processor only), tokenizers; Linux on x86-64 with AVX2; 1 GB of memory. `test` takes 10 to 30
minutes for a run, `judge` two."""

import os
import sys
from pathlib import Path

WORK = Path(os.environ.get("WORK", "work")).resolve()
EXPERIMENTS = Path(__file__).resolve().parents[2] / "experiments"
sys.dont_write_bytecode = True  # exam.sh refuses to start if it finds files that do not belong to the package
sys.path[:0] = [str(EXPERIMENTS / "exam"), str(EXPERIMENTS / "exam_after")]

import old  # noqa: E402

old.BAG, old.ROWS = str(WORK / "logs" / "own_%d_%03d.npz"), str(WORK / "rows") + "/"
old.READ, old.KEY, old.STORE = str(WORK / "repair32") + "/", WORK / "truth32.npz", WORK / "repair32" / "steps"
old.S = str(WORK / "none") + "/"  # names of repositories for the audit; the test of the two logs does not need them
RUNS = ("r30-1", "r30-2", "r32")


def main(what="", run="", reader="C"):
    if what == "store":
        return old.store()
    if run not in RUNS:
        raise SystemExit("runs: " + ", ".join(RUNS))
    if what == "test":
        import pick
        import twologs

        folder = WORK / "two_logs" / run
        folder.mkdir(parents=True, exist_ok=True)
        twologs.test(pick.pick(run)[0], reader, folder / f"twologs_{reader}")
    elif what == "judge":
        import judge

        judge.main(run, WORK / "judge")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(*sys.argv[1:])
