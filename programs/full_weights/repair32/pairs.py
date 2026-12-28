"""Steps with two blocks: were the first 64 prompts to finish trained on, and the others not?

Which prompts come first is told by the clock of their files alone (as in used.py), whether they were trained on by the input embedding.

Reads WORK/repair32/blk/, final_*.npz (proof.py), map.json. Writes nothing; prints one line for each of the 22 extra blocks. Seconds."""

import datetime

import numpy as np
from common import W, block
from sched import EXTRA, STEP

seconds = lambda x: datetime.datetime.strptime(str(x), "%y%m%d%H%M%S").replace(tzinfo=datetime.timezone.utc).timestamp()
total = np.zeros((2, 4), int)
print("blocks, step | complete prompts in each | seconds from the first response to the 64th complete prompt | used from each")
print("     | proved trained, proved not trained, open, no completed response: prompts used; prompts thrown away")
for e in sorted(EXTRA):
    m = e - 1
    p = np.load(W + f"final_{max((STEP[m] + 10) // 10 * 10 - 1, 9)}.npz")
    R, t0 = [], None
    for b in (m, e):
        q = block(b, noview=True)
        t0 = min(map(seconds, q["stamp"])) if t0 is None else t0
        z = p["block"] == b
        for t in np.unique(q["task"]):
            g = q["task"] == t
            C = g & (q["status"] == 0)
            still, moved = (bool((p[k][z][C] > 0).any()) for k in ("still", "moved"))
            R.append((float(q["mtime"][g].max() - t0), b, int(g.sum()), int(C.sum()), still, moved))
    full = sorted(r for r in R if r[2] == 8)
    cut = full[63][0] if len(full) >= 64 else 9e9
    res = np.zeros((2, 4), int)
    for r in R:
        res[int(not (r[2] == 8 and r[0] <= cut)), 0 if r[5] else 1 if r[4] else 2 if r[3] > 0 else 3] += 1
    first = [r for r in full if r[0] <= cut]
    print(f"{m} and {e}, step {STEP[m]} |", *(sum(r[1] == b for r in full) for b in (m, e)), "|", round(cut), "|", end=" ")
    print(*(sum(r[1] == b for r in first) for b in (m, e)), "|", res[0].tolist(), res[1].tolist())
    total += res
print("all", total.tolist())
