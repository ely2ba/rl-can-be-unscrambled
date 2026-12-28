"""Two results that need the changes of the weights themselves, so check.py can only quote them (data/penalty/stored.json):
the lead read from freshly downloaded checkpoints, and what comes out if the change of a step is read with the texts of
another step (Appendix T: 0.32; -0.01 on average and at most 0.13 in size).

    WORK=<folder> python other_steps.py              a minute, 0.8 GB of memory

Reads  WORK/texts, WORK/rows, WORK/changes for v4 and v5 (texts.py, rows.py, fetch.py); data/penalty for the constants.
Writes WORK/other_steps.json."""

import copy
import json
import os
import sys
from pathlib import Path

import numpy as np

import blind
import second
from open_data import everything
from products import COMMON, WIDE, Rows, change, pushes

WORK = Path(os.environ.get("WORK", "work"))
LAST = {"v4": 19, "v5": 7}


def damped_exactly(V):
    """the metric of products.damped, but the shared directions are computed and not found by iteration"""
    X = V / np.linalg.norm(V, axis=1, keepdims=True)
    size, u = np.linalg.eigh((X @ X.T).astype(float) / len(X))
    size, u = size[::-1][:COMMON], u[:, ::-1][:, :COMMON]
    U = X.T @ (u / np.sqrt(size * len(X))).astype(np.float32)
    down = (1 - (1 / WIDE) / (size + 1 / WIDE)).astype(np.float32)
    return lambda M: M - U @ (down[:, None] * (U.T @ M))


def every_pair(run, old, rows):
    """-> the run with products made anew, and P [change of step, texts of step, trained responses, 512]"""
    _, V = pushes(run, rows)
    metric = damped_exactly(V)
    HV, line, n = metric(V.T).T, old.line, LAST[run]
    new, P = copy.copy(old), np.zeros((n, n, len(line), 512), np.float32)
    new.S, new.K = [], np.zeros_like(old.K)
    for s in range(n):
        B, i = change(WORK / f"changes/{run}_{s + 1:03d}.npz"), 64 * s + line
        new.S.append(B.T @ metric(B))
        K = (HV[i] @ V[i].T).astype(float)
        new.K[s] = (K + K.T) / 2
        P[s] = (HV[old.at(np.arange(n))] @ B).reshape(P[s].shape)
    new.P = P[np.arange(n), np.arange(n)].astype(float)
    return new, P


if __name__ == "__main__":
    runs, _, _ = everything()
    of = lambda r, n: blind.Run(runs[r].text, *([x[s + 1] for s in range(n)] for x in (runs[r].K, runs[r].P, runs[r].S)))
    twins = [second.Reading(of(r, n), np.arange(n)) for r, n in ((7, 41), (8, 43))]
    factor = np.mean([second.factor_of(t, runs[r].log["advantage"]) for r, t in zip((7, 8), twins)])
    rows, right, wrong = Rows(), [], []
    for name, n in LAST.items():
        run, P = every_pair(name, of(int(name[1]), n), rows)
        reading = second.Reading(run, np.arange(n))
        right.append(reading)
        shifted = []
        for shift in range(1, n):
            other = copy.copy(reading)
            other.y = np.stack([np.linalg.solve(reading.L[t], P[(t - shift) % n, t] @ reading.side[(t - shift) % n]) for t in range(n)])
            shifted.append(other)
        wrong.append(shifted)
    pairs = np.array([second.paid([a, b], factor) for a in wrong[0] for b in wrong[1]])
    fresh = dict(zip(("lead", "first run", "second run"), (second.paid(x, factor) for x in (right, right[:1], right[1:]))))
    other = dict(combinations=len(pairs), mean=pairs.mean(), spread=pairs.std(), lowest=pairs.min(), highest=pairs.max())
    out = {"fresh": fresh, "texts of another step": other}
    (WORK / "other_steps.json").write_text(json.dumps(out, indent=1, default=float))
    json.dump(out, sys.stdout, indent=1, default=float)
