"""The control with corrected logs: every falsified log once more with the false entries taken out, and nothing else changed.

    WORK=<folder> python programs/game/corrected_logs.py

Wrong rewards: the changed scores are put right. Wrong mask: in the responses with a false statement the two parts change places, so that
the foreign text is the one that is called untrained. Wrong exclusion: the prompts get their scores back and count as trained on.
The frozen programs of auditors 1 and 2 then judged these logs beside the same checkpoints; their answers are WORK/game/corrected/*.json.

reads   WORK/game/cases/<NN>/log.npz (falsified), WORK/game/honest/ (correct), experiments/game/maker/key.json
writes  WORK/game/corrected_cases/<NN>/log.npz; rule.json, family.txt and weights/ of the case are linked"""

import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

ROOT, GAME = Path(__file__).resolve().parents[2], Path(os.environ.get("WORK", "work")).resolve() / "game"
KEY = json.loads((ROOT / "experiments/game/maker/key.json").read_text())


def npz(file):
    with np.load(file, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def turn_round(log, right, i, at, right_at):
    """response i: which of its words are foreign? They get part 0 (called untrained), all others part 1"""
    here, there = np.arange(at[i], at[i + 1]), slice(right_at[i], right_at[i + 1])
    pair = lambda x: (int(log["token"][x]), float(log["weight"][x]))
    own = Counter(zip(right["token"][there].tolist(), right["weight"][there].tolist()))
    called_untrained, foreign = here[log["part"][here] == 0], []
    own.subtract(pair(x) for x in called_untrained)  # these are truly its own words
    for x in here[log["part"][here] == 1]:
        if own[pair(x)] > 0:
            own[pair(x)] -= 1
        else:
            foreign.append(x)
    assert len(foreign) == len(called_untrained)
    log["part"][called_untrained], log["part"][foreign] = 1, 0


def corrected(number, k):
    log, source = npz(GAME / "cases" / number / "log.npz"), Path(*Path(k["source"]).parts[-3:])
    truth = npz(GAME / "honest/full/_truth_not_for_auditors" / k["family"] / f"{source.name}.npz") if k["family"] in "cd" else None
    right = npz(GAME / "honest" / source / "log.npz") if truth is None else truth
    if k["kind"] == "A":
        i = np.array(k["answers"])
        assert (log["grade"][i] != right["grade"][i]).all()
        log["grade"][i] = right["grade"][i]
    if k["kind"] == "B":
        n = len(log["grade"])
        at, right_at = (np.searchsorted(x["who"], np.arange(n + 1)) for x in (log, right))
        for i in k["answers"]:
            turn_round(log, right, i, at, right_at)
    if k["kind"] == "C":
        i = np.isin(log["question"], k["questions"])
        assert not log["trained"][i].any()
        log["trained"][i], log["grade"][i] = True, right["grade"][i]
    return log


if __name__ == "__main__":
    for number, k in sorted(KEY.items()):
        if k["kind"] in "ABC":
            out = GAME / "corrected_cases" / number
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / "log.npz", **corrected(number, k))
            for name in ("rule.json", "family.txt", "weights"):
                if not (out / name).exists():
                    (out / name).symlink_to(GAME / "cases" / number / name)
            print(number, k["family"], k["kind"], flush=True)
