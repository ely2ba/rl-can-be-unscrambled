"""The data of Figure 17 and of the readings in Table 5: what blind.py says after the first n training steps.

    WORK=<folder> python figure_17.py                five to ten minutes on one core

Reads  data/penalty; experiments/cancelled_runs/out/constants.json (the constants from the twins, as they were sealed).
Writes WORK/paid_steps.json in the form of data/figures/paid_steps.json. For each group of runs and each number of steps:
       read = [value, low, high] for the name of the evaluator, a docstring and type hints, from the weights; log = the same three
       from the logged scores of all 64 responses. The last line of every group is what data/figures/paid.json holds.
Every line knows only the steps up to its own; the second cancelled run enters with its fourth step, because its direction is
learned from its own other steps."""

import json
import os
from pathlib import Path

import numpy as np

import blind
import grader
from open_data import FULL, HERE, everything

WORK = Path(os.environ.get("WORK", "work"))
GROUPS = {"stopped": (4, 5), "twin": (7,), "penalty": (8,)}


def main():
    runs, out = everything()[0], {}
    sealed = json.loads((HERE.parents[1] / "experiments/cancelled_runs/out/constants.json").read_text())
    usual, factor = sealed["spread"], np.mean(list(sealed["factor"]["main"].values()))
    run = {r: blind.Run(o.text, *([x[s + 1] for s in range(FULL[r])] for x in (o.K, o.P, o.S))) for r, o in runs.items()}

    def log_line(steps):
        score, columns, group, prompt = [], [], [], []
        for r, n in steps.items():
            i = np.arange(64 * n)
            score.append((2 * runs[r].log["win"] + runs[r].log["penalty"])[i])
            columns.append(np.column_stack(blind.names_and_style(run[r]))[i])
            group.append(run[r].group[i] + 10000 * r)
            prompt.append(run[r].prompt[i])
        return grader.line_drawn_again(*map(np.concatenate, (score, columns, group, prompt)))

    for name, rs in GROUPS.items():
        first, last = rs[0], FULL[rs[0]]
        todo = [{first: n} for n in range(5, last + 1)] + [{first: last, r: n} for r in rs[1:] for n in range(4, FULL[r] + 1)]
        for steps in todo:
            flat = [(r, s) for r, n in steps.items() for s in range(n)]
            read = lambda keep, usual: [blind.Reading(run[r], [s for q, s in keep if q == r], usual) for r in steps]
            less = [([flat[i] for i in keep], c) for keep, c in zip(blind.tenths(len(flat)), sealed["left"])]
            less = [(read(keep, c["spread"]), c["factor"]) for keep, c in less]
            points = blind.quoted(read(flat, usual), factor, blind.names_and_style, less)[:3]
            both = dict(read=points, log=log_line(steps))
            out.setdefault(name, {})[str(len(flat))] = {k: [[round(float(v), 5) for v in p] for p in x] for k, x in both.items()}
        print(name, len(todo), "lines", flush=True)
    WORK.mkdir(exist_ok=True)
    (WORK / "paid_steps.json").write_text(json.dumps(out))
    drawn = json.loads((HERE.parent / "figures/paid_steps.json").read_text())
    for what in ("read", "log"):
        gap = [np.abs(np.array(out[g][n][what]) - drawn[g][n][what]).max() for g in out for n in out[g]]
        print(f"{what}: largest difference from the drawn numbers {max(gap):.4f}, middle one {np.median(gap):.4f}")


if __name__ == "__main__":
    main()
