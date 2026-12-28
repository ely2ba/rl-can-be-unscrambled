"""Is the key of the game right? Compares the truth in data/game/logs.npz with the files that the owners of the runs published.

    WORK=<folder> python programs/game/check_key.py

For every response of a log: the published score must equal the column reward_trained, and whether the response was trained on must agree
with the column used. The false entries of a log are then exactly the rows in which reward_in_log or used_in_log differ from these.
(False statements about masked text stand in the column foreign; the published tables show that every token was trained on.)
The 30 logs of Coding-32B, Sales-27B, Repair-30B and Repair-32B are compared with the correct logs that build/ made from the public files
(those that lie in WORK), the three of Judged-49B with their public tables (150 MB, by HTTPS).

reads   data/game/logs.npz, logs.json; WORK/game/honest/       writes  nothing"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "build"))
from net import HUB, get  # noqa: E402
from places import HONEST, ROOT, folder, logs  # noqa: E402

JUDGED = "datasets/rlundqvist/exp14-rl-runs/resolve/387f9e091d9f61835aae32711b33baba5742ae9f/results/fortress_v7_bcb_leak_gemma"


def rebuilt(group, number):
    """-> scores and which responses were trained on, from the correct log; None if it was not built"""
    file = folder(group, number) / "log.npz"
    if not file.exists():
        return None
    if group in "cd":  # the log hides the scores of the prompts called excluded; the file beside it has them
        file = HONEST / f"full/_truth_not_for_auditors/{group}/{number}.npz"
    with np.load(file, allow_pickle=False) as z:
        return z["grade"], z["trained"]


def published(first, last):
    """Judged-49B: one public table a step, every response was graded and may be drawn"""
    rows = [x for r in range(first, last + 1) for x in get(f"{HUB}{JUDGED}/round_{r:02d}/scored_rollouts.jsonl").splitlines() if x.strip()]
    return np.array([json.loads(x)["reward"] for x in rows], np.float32), np.ones(len(rows), bool)


if __name__ == "__main__":
    with np.load(ROOT / "data/game/logs.npz", allow_pickle=False) as z:
        table = {k: z[k] for k in z.files}
    counted = {x["log"]: x for x in json.loads((ROOT / "data/game/logs.json").read_text()) if x["kind"] != "further log"}
    for group, number, game, run, first, last in logs("abcde"):
        if game not in counted:
            continue
        right = rebuilt(group, number) if group != "e" else published(first, last)
        if right is None:
            print(f"log {game:2d}: not in {HONEST}")
            continue
        own = {k: v[table["log"] == game] for k, v in table.items()}
        score = np.isclose(right[0], own["reward_trained"], atol=1e-4, equal_nan=True)
        listed = own["used"] & ~right[1] & (own["tokens"] > 0)  # called used, but nothing was learned from it
        if group in "cd":  # allowed there: all responses to the prompt have the same score, and the log always called it used
            listed &= ~own["used_in_log"]
        use = ~((right[1] & ~own["used"]) | listed)
        false = (own["used_in_log"] != own["used"]) | (own["used_in_log"] & (own["reward_in_log"] != own["reward_trained"]))
        print(
            f"log {game:2d}, {counted[game]['kind']}: of {len(score)} responses, score as published {score.sum()}, "
            f"use as published {use.sum()}; false rewards or exclusions in the log of the game: {false.sum()}",
            flush=True,
        )
