"""Rehearsal with a made-up change: the REAL log of the main run, but no weight of it. The 640 columns of the change are made from the log's own rewards and noise, so the right answers are known: every true log is true, every false one false.
    change = (sum over responses of  pay x (1 + scatter) x v  +  noise) x loadings of the columns  +  twice as much noise of every column by itself
The first noise is common to all columns; no choice of the direction can remove it. It grows towards the loud axes (variance of a row from 1 down to 1/3).
What it shows: whether the programs do what they should on 390 steps, and how many true logs ring if nothing is wrong. It proves nothing about the method.
    python made_up.py <strength: the larger, the less noise beside the pay> <scatter of the pay from response to response, .5 = strong> <folder for the results>"""
import sys
from pathlib import Path

from twologs_late import DATA, test
from late import J, Late, LateWorld
from base import say
import numpy as np
from tests32 import steps


def change(run, strength, scatter, seed=1):
    """the made-up change in the turned axes, [5120, 640]"""
    dice, world = np.random.default_rng(seed), LateWorld.__new__(LateWorld)
    world.run = run
    y, clean, common = np.zeros(J), np.zeros(J), np.zeros((J, 3))
    for t in run.table.values():
        paid, F = world.centered(t, t.pay[:, None])[t.on], run.arrived(t, run.a, run.last)[t.on, None]
        y += (t.V * (F * paid * (1 + scatter * dice.normal(size=paid.shape)))).sum(0)
        clean += (t.V * (F * paid)).sum(0)
        common += (t.V * F).T @ np.c_[np.ones(t.N), t.L / 1000, t.S > 0][t.on]
    size = np.maximum(1 / 3, 1 - .667 * np.minimum(np.log(np.arange(1, J + 1)) / np.log(2000), 1))         # variance of the noise of a row
    a, b = common / np.sqrt(size)[:, None], clean / np.sqrt(size)
    left = b - a @ np.linalg.lstsq(a, b, rcond=None)[0]
    noise = np.sqrt(size) * np.sqrt((left ** 2).sum()) / strength
    y = (y + noise * dice.normal(size=J))[:, None] * dice.normal(1, .5, 640)
    return (y + 2 * noise[:, None] * dice.normal(size=y.shape)) * 100


if __name__ == "__main__":
    strength, scatter, folder = float(sys.argv[1]), float(sys.argv[2]), Path(sys.argv[3])
    folder.mkdir(parents=True, exist_ok=True)
    run = Late("Tests-32B, second run, made-up change", steps(DATA / "t02"), 0, 390)
    run.once = True
    run.Y = change(run, strength, scatter)
    say("made-up change, strength", strength, "scatter", scatter)
    test(run, "C", folder / f"made_up_{sys.argv[1]}_{sys.argv[2]}")
