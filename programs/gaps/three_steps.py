"""Three steps of the Contest-27B logs that ../lora_runs/contest/make.py cannot read. Two (rl32-sft-anti-s1 step 21, rl32f-opd-anti-s2 step
24) hold unusual line marks (U+2028 and the like) inside a response, at which Python's splitlines() cuts; here lines end at \\n alone. The
third (rl32-sft-pro-s2 step 24) has more than 65,535 different tokens, too many for the fast counter; tokens that occur once or twice are
counted as one here. Everything else is done by the same program.

    python three_steps.py

reads   the public logs, and what make.py reads
writes  WORK/contest27b/extra/log_<run>_<step>.npz, for contest_readings.py and for ../distance/contest27b"""

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lora_runs" / "contest"))
import lab  # noqa: E402
import make  # noqa: E402

STEPS = (("rl32-sft-anti-s1", 21), ("rl32-sft-pro-s2", 24), ("rl32f-opd-anti-s2", 24))
OUT = Path(os.environ.get("WORK", "work")) / "contest27b" / "extra"
fast = make.push


def rollouts(run, step):
    url = f"{lab.HUB}{lab.repo(run)}/resolve/{lab.revision(lab.repo(run))}/logs/rollouts/{step}.jsonl"
    return [json.loads(x) for x in lab.get(url).decode("utf-8").split("\n") if x.strip()]


def push(x, row, pos, different, rows, *more):
    if different < 65000:
        return fast(x, row, pos, different, rows, *more)
    count = np.bincount(x, minlength=different)
    kept = np.flatnonzero(count > 2)
    number = np.full(different, len(kept))
    number[kept] = np.arange(len(kept))
    some, mass, own, left = fast(number[x], row, pos, len(kept) + 1, rows, *more)
    whole = np.zeros((rows, different))
    whole[:, kept] = some[:, :-1]
    return whole, mass, own, left


if __name__ == "__main__":
    make.rollouts, make.push = rollouts, push
    OUT.mkdir(parents=True, exist_ok=True)
    for run, step in STEPS:
        make.one(run, step, str(OUT / f"log_{run}_{step:03d}.npz"))
