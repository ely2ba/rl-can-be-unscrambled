"""Repair-30B, second program, before griddirs.py: full rows of the output matrix of the most written words (numbers below 32,768) in all
checkpoints of a run; only for finding directions and the noise of the rows.

    python top.py <run>

reads   WORK/second/out/top.npy (writers.py)        writes  WORK/second/out/top_<run>.npy, raw 16-bit numbers; 3 GB of traffic
for run 1"""

import sys
from net import *
import os

O = os.environ.get("WORK", "work") + "/second/out/"
run = int(sys.argv[1])
ids = np.load(O + "top.npy")
ids = ids[ids < 32768]
t0 = time.time()
S = SAVES[run] if run == 1 else SAVES[2][1:]
f = O + "top_%d.npy" % run
M = np.lib.format.open_memmap(f, "w+" if not os.path.exists(f) else "r+", np.uint16, (len(S), len(ids), DM))
done = f + ".done"
have = set(json.load(open(done))) if os.path.exists(done) else set()
for i, k in enumerate(S):
    if k in have:
        continue
    T = Tab(run, k, "lm_head.weight")
    for a in range(0, 32768, 4096):
        x = T.rows(a, a + 4096)
        q = (ids >= a) & (ids < a + 4096)
        M[i, np.flatnonzero(q)] = x[ids[q] - a]
    M.flush()
    have.add(k)
    json.dump(sorted(have), open(done, "w"))
    print(run, k, "%.0f s" % (time.time() - t0), flush=True)
print("done", flush=True)
