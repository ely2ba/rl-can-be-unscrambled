"""Coding-32B, two runs: for every step the inner products of all responses' pushes (reasoning; rest) with each other and with the change of
the weights along one direction, exactly as ../words.py computes them. Everything about false masks is a sum of these numbers.

    python coding_equations.py        3 minutes, 1.3 GB

Direction: run 3 from its other half, run 4 from run 3.

reads   WORK/coding_fetched/ (../apollo.py fetch), WORK/coding/in/table_<run>.npz (../coding/word_tables.py: the prompts' names)
writes  WORK/masks/coding.npz"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # read.py, apollo.py, sales.py
import re
import time

WORK = Path(os.environ.get("WORK", "work"))


import numpy as np
from apollo import Apollo
from read import Direction, centre, sides, unsmear
from words import thought

F = WORK / "coding_fetched"
RUNS = (("run-3", 61, 157), ("run-4", 61, 116))
t0 = time.time()
x = Apollo(F)
x.listen("run-3", range(61, 157))
print("listened", f"{time.time() - t0:.0f} s", flush=True)
out = {k: [] for k in ("run", "step", "gram", "read", "size", "pay", "adv", "problem", "paid", "long", "thinks", "letter", "live")}
info = {}
for n, (run, first, last) in enumerate(RUNS):
    steps = {s: x.step(run, s) for s in range(first, last)}
    live = [s for s in steps if steps[s].live]
    print(run, "steps", len(steps), "live", len(live), f"{time.time() - t0:.0f} s", flush=True)
    if n == 0:
        half = sorted(live)[len(live) // 2]
        whole, early, late = (
            Direction([steps[s] for s in live]),
            Direction([steps[s] for s in live if s < half]),
            Direction([steps[s] for s in live if s >= half]),
        )
    del steps
    x.sides.clear()
    t = np.load(WORK / f"coding/in/table_{run}.npz")
    pid = dict(zip(t["steps"].tolist(), t["pid"]))
    grp = dict(zip(t["steps"].tolist(), t["grp"]))
    for s in range(first, last):
        a = np.load(F / f"answers {run} {s}.npz")
        m = len(a["pay"])
        think = thought(a["word"], a["answer"])
        pay = np.zeros(m)
        pay[a["paid"]] = centre(a["pay"], a["problem"], a["paid"])
        names = np.array([pid[s][list(np.unique(grp[s])).index(g)] for g in a["problem"]])
        letter = np.array([(lambda q: min(ord(q[1]) - 65, 6) if q else -1)(re.match(r"^\d+_([A-Z])\d?\.", p)) for p in names])
        for k, v in dict(
            run=n,
            step=s,
            pay=pay,
            adv=a["pay"],
            problem=a["problem"],
            paid=a["paid"],
            long=a["long"],
            thinks=np.bincount(a["answer"], think, m) / np.maximum(np.bincount(a["answer"], minlength=m), 1),
            letter=letter,
            live=s in live,
        ).items():
            out[k].append(v)
        u = (whole if n else late if s < half else early).w.reshape(-1, 32)
        now = x.b(run, s)
        c = unsmear(x.b(run, s + 1) - now, now - x.b(run, s - 1))
        y = x.quiet(sum(k @ w for k, w in zip(c, u))[:, None])[:, 0]
        v = np.concatenate([sides(a["answer"], a["word"], np.where(q, a["weight"], 0), x.rows, m) for q in (think, ~think)])
        v = x.quiet(v.T).T.astype(np.float64)
        out["gram"].append((v @ v.T).astype(np.float32))
        out["read"].append(v @ y)
        out["size"].append(float(np.linalg.norm(y)))
    print(run, "done", f"{time.time() - t0:.0f} s", flush=True)
np.savez_compressed(WORK / "masks/coding.npz", **{k: np.array(v) for k, v in out.items()})
import resource

print("saved", f"{time.time() - t0:.0f} s, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024} MB")
