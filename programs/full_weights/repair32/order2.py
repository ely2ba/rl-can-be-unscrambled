"""Which ten steps does a block of the log belong to? Read from the input embedding, without any use of the order of the numbers.

A word that one single block of the whole log had in view tells it: its row changed for the first time before the checkpoint that follows
the training on this block. Prints for every block how many such words it has and before which checkpoint their rows first moved. All 698
of them moved first in the interval that map.json gives to their block, none in another one.

Reads  WORK/repair32/blk/ (walk.py), first.npy (first_change.py)
Writes WORK/repair32/inview.npz (which words a block had in view). About two minutes, 0.5 GB."""

import glob
import os

import numpy as np
from common import SAVES, V, W, block, first

F = first()
have = sorted({int(f.split("/")[-1][:3]) for f in glob.glob(W + "blk/*_*.npz")})
cache = W + "inview.npz"
old = dict(np.load(cache)) if os.path.exists(cache) else {}
T = {}
for b in have:
    k = f"{b}"
    if k in old and old["n" + k] == sum(len(np.load(f)["num"]) for f in glob.glob(f"{W}blk/{b:03d}_*.npz")):
        T[b] = np.unpackbits(old[k], count=V).astype(bool)
        continue
    q = block(b)
    f = np.zeros(V, bool)
    for v in q["view"]:
        f[v] = True
    T[b] = f
    old[k] = np.packbits(f)
    old["n" + k] = len(q["num"])
np.savez(cache, **old)
X = np.array([T[b] for b in have])
n = X.sum(0)
lone = n == 1
who = X.argmax(0)
print("words that one block alone had in view:", int(lone.sum()), "of", int((n > 0).sum()), end="; ")
print("words that no block had in view:", int((n == 0).sum()), ", of these rows changed:", int(((n == 0) & (F < 999)).sum()))
print("block | words only it had | never moved | moved first in the interval that ends at 9 19 ... 179")
for i, b in enumerate(have):
    q = lone & (who == i)
    print(b, int(q.sum()), int((q & (F == 999)).sum()), "|", " ".join(str(int((q & (F == s)).sum())) for s in SAVES))
