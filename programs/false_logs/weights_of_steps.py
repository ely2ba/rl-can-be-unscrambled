"""How much of the rewards of each ten steps has reached the final model: learned from the one change between the first and
the last model, as the test does it, and seen directly in the checkpoints that were saved every ten steps.

    python weights_of_steps.py <r30-1|r30-2|r32>   -> WORK/two_logs/<run>/weights.npz
    first_step: first step of every ten (the last piece may hold eleven) | learned: weight that the test learns, mean 1
    checkpoints: how far one success moved the rows in these ten steps alone, read along the same direction, mean 1

In the two Repair-30B runs the first ten steps were read along another direction, so they are left out of the comparison.
The test never sees the checkpoints in between. Reads the tables of older_runs.py. 0.6 GB of memory, 5 to 15 minutes."""

import sys

import older_runs
from older_runs import WORK
from base import say
import numpy as np
from pick import pick
from world import World


class Along(World):
    """a stretch of steps, read along a given direction"""

    def __init__(self, run, a, b, direction):
        self.given = direction
        super().__init__(run, a, b)

    def direction1(self, Y):
        return self.given

    def direction2(self, Y, a, rounds=2):
        return self.given


def main(name):
    run, _ = pick(name)
    whole = World(run, 0, run.last, course=True)
    straight = World(run, 0, run.last)
    first, seen = [], []
    for a, b in zip([0] + run.saves[:-1], run.saves):
        part = Along(run, a, b, straight.dir)
        first.append(a + 1)
        seen.append(part.un * float(part.dir @ straight.dir))
        say(name, f"steps {a + 1} to {b}: one success moves the rows by {seen[-1]:.3f}")
    seen, learned, use = np.array(seen), whole.piece, slice(0 if name == "r32" else 1, None)
    seen = seen / seen[use].mean()  # the sign of a direction means nothing; this makes it positive
    say(
        name,
        "learned",
        learned.round(2),
        "| in the checkpoints",
        seen.round(2),
        "| correlation %.2f" % np.corrcoef(learned[use], seen[use])[0, 1],
    )
    folder = WORK / "two_logs" / name
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "weights.npz", first_step=np.array(first), learned=learned, checkpoints=seen)


if __name__ == "__main__":
    if sys.argv[1:2] == [] or sys.argv[1] not in older_runs.RUNS:
        raise SystemExit(__doc__)
    main(sys.argv[1])
