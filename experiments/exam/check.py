"""Is the log what its card says, and is there enough of it? Looks at the log alone, before any reward is compared with a weight.
    python check.py <run>        exit code 3: not enough for the tests, the substitute takes its place"""
import json
import sys
from pathlib import Path

from base import keep, say
import numpy as np
from runs import RUNS, WORK


def check(name):
    run, folder = RUNS[name], Path(WORK) / name
    f = json.loads((folder / "facts.json").read_text())
    table, out, card = {int(t["step"]): t for t in f["table"]}, dict(differs=[]), run["card"]
    for key, column, factor, slack in (("solved", "above_zero", 1., lambda x: .011), ("written", "length", 1e-3, lambda x: .25 * x)):
        c = [(i, v, table[i + 1][column] * factor) for i, v in card.get(key, {}).items() if i + 1 in table]
        bad = [(i, v, round(x, 3)) for i, v, x in c if abs(x - v) > slack(v)]
        out[key] = dict(compared=len(c), differing=bad)
        if len(bad) > .1 * len(c):
            out["differs"].append(key)
    rows = [t["responses"] for t in f["table"]]
    if np.mean(np.array(rows) == card["responses"]) < .9:
        out["differs"].append("responses a step")
    if f["rows_with_another_step"]:
        out["differs"].append("steps written in the rows")
    mixed = 0
    for k in table:
        z = np.load(folder / f"s_{k:03d}.npz")
        g = np.unique(z["group"], return_inverse=True)[1]
        r = z["reward"] > (0 if name == "exam" else np.median(z["reward"]))
        n, s = np.bincount(g), np.bincount(g, r)
        mixed += int(((s > 0) & (s < n)).sum())
    out.update(mixed_questions=mixed, missing_steps=f["missing"], enough=bool(mixed >= 300 and len(f["missing"]) <= .1 * run["last"]))
    keep(folder / "check.json", out)
    say("questions with successes and failures:", mixed, "| steps missing:", len(f["missing"]), "| numbers of the card compared, differing:", *(f"{k} {out[k]['compared']}, {len(out[k]['differing'])};" for k in ("solved", "written")))
    say("differs in:", ", ".join(out["differs"]) or "nothing", "| enough for the tests:", out["enough"])
    return out


if __name__ == "__main__":
    raise SystemExit(0 if check(sys.argv[1])["enough"] else 3)
