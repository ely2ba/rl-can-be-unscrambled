"""Repair-30B: the words that are ranked, from the texts alone: every token in 2% to 80% of the trained responses of a run.

python words_30b.py 1    or 2; writes search_30b/cand_<run>.npz"""

import sys
from model import *

run = int(sys.argv[1])
last = {1: 200, 2: 130}[run]
n = np.zeros(V)
N = 0
mix = np.zeros(V)
for k in range(1, last + 1):
    s = step_(run, k)
    if s is None:
        continue
    key = np.unique(s.a * V + s.w)
    a, w = key // V, key % V
    ok = s.on[a]
    n += np.bincount(w[ok], minlength=V)
    N += s.on.sum()
f = n / N
c = np.flatnonzero((f >= 0.02) & (f <= 0.8))
print(
    run,
    "answers",
    N,
    "suspects",
    len(c),
    "share: 2-5 %",
    (f[c] < 0.05).sum(),
    "5-20 %",
    ((f[c] >= 0.05) & (f[c] < 0.2)).sum(),
    "20-80 %",
    (f[c] >= 0.2).sum(),
    flush=True,
)
np.savez(HERE + "cand_%d.npz" % run, word=c, share=f[c])
