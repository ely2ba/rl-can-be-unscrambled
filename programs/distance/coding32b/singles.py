"""Readings of single responses of Coding-32B from checkpoints further and further apart.

    python singles.py run-3 run-4 80 1,2,5,10,20,40,80          25 minutes, 1 GB
    python singles.py run-4 run-3 40 1,2,5,10,20,40              5 minutes, 0.7 GB

run; the sister run whose reading direction and constants are used (first.py), so that no reward of the run itself chooses them; length
of the window in steps; distances between checkpoints in steps of 64 responses. Five windows begin after step 60, 64, 68, 72 and 76.

reads   log/, dl/*_<run>.* (prep.py, rot.py, rnd.py), out/fit1_<sister>.npz (first.py)
writes  out/singles_<run>.npz: step, place in the step, prompt, reward (advantage that entered the loss, a passed test = 4), steps_apart,
        first (first step of each window), reading [responses, distances, windows], nan outside the window"""

import sys

import numpy as np
from core import ME, Fit, Run, pairs

run, sister, length, apart = sys.argv[1], sys.argv[2], int(sys.argv[3]), [int(x) for x in sys.argv[4].split(",")]
first = [60, 64, 68, 72, 76]
z, r = np.load(ME + f"out/fit1_{sister}.npz"), Run(run)
known = dict(c=z["c"], g=z["g"], nu=z["nu"])
reading = np.full((len(r.step), len(apart), len(first)), np.nan, np.float32)
for j, a in enumerate(first):
    for i, k in enumerate(apart):
        f = Fit(r, range(a, a + length + 1, k), known=known)
        reading[f.ix, i, j] = f.single()
        right, all_ = pairs(reading[f.ix, i, j], r.adv[f.ix], r.lot[f.ix])
        print(f"steps {a} to {a + length}, checkpoints {k * 64} responses apart: {right / all_:.4f} of {all_} pairs", flush=True)
use = np.isfinite(reading).any((1, 2))
where = dict(step=r.step[use].astype(np.uint8), place=r.answer[use].astype(np.uint8), prompt=r.lot[use].astype(np.uint16))
where |= dict(reward=r.adv[use].astype(np.float32), steps_apart=np.array(apart, np.uint8), first=np.array(first, np.uint8))
np.savez_compressed(ME + f"out/singles_{run}.npz", reading=reading[use], **where)
