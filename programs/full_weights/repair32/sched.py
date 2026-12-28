"""Blocks of the log -> training steps. A module; as a program it prints the table.

Reads WORK/repair32/map.json: the blocks that take no step of their own. The trainer asked for one more block when too few of the prompts
of a block had come back complete; both blocks then belong to the same step. The list came from counting the files of each block, and
order2.py confirms it from the checkpoints alone. Block 200 belongs to step 179, the last one before the last checkpoint."""

import json

from common import W

EXTRA = set(json.load(open(W + "map.json"))["extra"])
STEP = {}
s = 179 + 3
for b in range(203, -1, -1):
    if b in EXTRA:
        STEP[b] = None
        continue
    STEP[b] = s
    s -= 1
MAIN = {v: k for k, v in STEP.items() if v is not None}
for b in EXTRA:
    STEP[b] = STEP[b - 1] if STEP.get(b - 1) is not None else None


def blocks_of(step):
    b = MAIN[step]
    return [b] + ([b + 1] if b + 1 in EXTRA else [])


if __name__ == "__main__":
    print({s: blocks_of(s) for s in sorted(MAIN)})
