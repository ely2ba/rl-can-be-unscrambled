"""The judge of the texts on the false logs of the two LoRA runs, once more, with its value for every word.

The sealed program experiments/late/judge_late.py stored only how many logs the best settings expose. This one builds the
same logs, asks the same judge and keeps the difference and the error of every word, so that the counts can be repeated.
No weight is opened.

    python judge_lora.py run3|tests32   -> WORK/judge/judge_<run>.npz

run3: Coding-32B, third continuation; tests32: Tests-32B, second run. Reads
    WORK/coding_32b/<parent|run-3>_<step>.npz   the logs of Coding-32B, one table per step
    WORK/tests_32b/step_<step>.npz              the log of Tests-32B (experiments/late/fetch.py log <folder>)
and compares its counts with experiments/late/results/judge_<run>.json. Half a minute, 1 GB of memory."""

import json
import os
import sys
from pathlib import Path

WORK = Path(os.environ.get("WORK", "work")).resolve()
EXPERIMENTS = Path(__file__).resolve().parents[2] / "experiments"
sys.dont_write_bytecode = True
sys.path[:0] = [str(EXPERIMENTS / name) for name in ("late", "exam", "exam_after")]


def without_weights():
    """experiments/late/late.py opens the start model as soon as it is imported; a stand-in made of ones is enough here"""
    import numpy as np

    load = np.load
    np.load = lambda file, *a, **k: (
        dict(last=np.ones(5120), behind=np.ones((20, 5120))) if str(file).endswith("norms.npz") else load(file, *a, **k)
    )
    J = 1
    import late

    np.load, late.J, late.push = load, J, lambda tok, weight, who, many: np.zeros((many, J), np.float32)
    late.LOGS = str(WORK / "coding_32b") + "/"
    return late


def run_of(name, late):
    if name == "run3":
        return late.Late("Coding-32B, run-3", late.coding(lambda k: "parent" if k <= 60 else "run-3", 60, 157), 60, 157)
    from tests32 import steps

    return late.Late("Tests-32B, second run", steps(WORK / "tests_32b"), 0, 390)


def main(name):
    late = without_weights()
    from judge_late import Lots
    from judge import GRID, JUDGES, exposed, judge
    from judge_parts import Table, true_guess
    from base import say
    import numpy as np

    stored = json.loads((EXPERIMENTS / "late" / "results" / f"judge_{name}.json").read_text())
    run = run_of(name, late)
    steps = [(k, run.table[k].N) for k in sorted(run.table)]
    run.table = {k: t for k, t in run.table.items() if t.on.any() and k > run.a}
    table, lots = Table(run), Lots(run, steps)
    values, of, _ = judge(table, true_guess(table, name, None), lots)
    for j in JUDGES:
        best = max((exposed(values[j], of, stored["alarms"], s, lots.m)["X"] for s in GRID), key=lambda v: list(v["found"].values()))
        say(name, j, "exposed", best["found"], "| as stored:", best["found"] == stored["judges"][j]["best"]["X"]["found"])
    (WORK / "judge").mkdir(parents=True, exist_ok=True)
    arrays = {f"{j} {x}": np.stack(v).astype(np.float32) for j in JUDGES for x, v in values[j].items()}
    np.savez_compressed(WORK / "judge" / f"judge_{name}.npz", J=lots.J, words=lots.c, natural=of["asis"], **arrays)


if __name__ == "__main__":
    if sys.argv[1:] not in (["run3"], ["tests32"]):
        raise SystemExit(__doc__)
    main(sys.argv[1])
