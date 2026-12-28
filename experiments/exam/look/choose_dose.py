"""AFTERWARDS (not in the plan): which guess of a token's chance goes along best with the true one, response by response inside the rows? One raw step of Repair-30B, where the trainer logged the true probabilities. No weights, no rewards.
    python look/choose_dose.py <tok_100.npz>        arrays: tok all tokens, st first places of the 512 responses, own written by the model, true 1 - p. The files (20 MB each) were made from the public step files 25 and 100 and deleted.
r inside rows: correlation of the row's pushes with the true ones, every row in units of its own size, responses minus the row's mean. info: r^2 / (1 - r^2) against that of the plain counts, first line = 1"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from base import guess, say
import numpy as np

z = np.load(sys.argv[1])
tok, st, own, true = z["tok"], z["st"], z["own"], z["true"][z["own"]].astype(float)
who, first = np.repeat(np.arange(len(st) - 1), np.diff(st))[own], []
key, at = np.unique(tok[own].astype(np.int64) * 512 + who, return_inverse=True)
row = np.unique(key // 512, return_inverse=True)[1]
ok = np.bincount(row)[row] >= 10                                           # rows with at least ten writers


def shape(dose):
    """pushes of every response on every row, in units of the row's usual push, minus the row's mean"""
    x = np.bincount(at, dose)
    x = x / (np.sqrt(np.bincount(row, x * x) / 512)[row] + 1e-9)
    return x - (np.bincount(row, x) / 512)[row]


truth = shape(true)


def show(name, dose):
    r = np.corrcoef(shape(dose)[ok], truth[ok])[0, 1]
    first.append(r * r / (1 - r * r))
    say("%-46s r inside rows %.4f | info %.2f" % (name, r, first[-1] / first[0]))


show("plain counts", np.ones(len(true)))
for sizes in ((1, 2, 3, 4), (1, 2, 3, 4, 6, 8), (1, 2, 3, 5, 8, 12), (1, 2, 3, 5, 8, 12, 20), (1, 2, 4, 8, 16, 32), (2, 4, 8, 16)):
    t0 = time.time()
    p = guess(tok, st, sizes, bits=28)[own].astype(float)
    for power in (1, 2, 4):
        show(f"contexts {sizes} power {power} ({time.time() - t0:.0f} s)", (1 - p) ** power)
