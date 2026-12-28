"""A guess for Repair-32B that knows no reward of this run (81.4% from step 20 on): its texts, the public task files, and the logs of the two
Repair-30B runs with their rewards. The judge is learned on the two other runs and used on Repair-32B as it is.

    WORK=<folder> python judge_other_runs.py

Reads  WORK/judge/columns.npz
Writes WORK/judge/r2.npz: logistic, trees = scores of the two learners for every running number of Repair-32B. The guess is their sum, each
       divided by its spread. The rewards of Repair-32B serve only for the last line that is printed. 1.5 GB of memory, two minutes."""

import numpy as np
from judge_files import H, N, N32
from learners import Trees, accuracy, centre, logistic, neighbours, pairlist, right, standard

f = np.load(H + "columns.npz")
y, group, step, prompt, trained = (f[k] for k in ("y", "set", "step", "prompt", "trained"))
known = (group > 0) & np.isfinite(y) & f["there"]
likeness = tuple(f[k] for k in ("sim", "sat", "mem", "mat"))
Z = np.concatenate([np.nan_to_num(f["X"]), neighbours(likeness, y, known, f["there"], prompt, N)], 1)


def rows(q):
    i = np.flatnonzero(q)
    return i[np.argsort(prompt[i], kind="stable")]


D = {}
for run in (1, 2):
    i = rows((group == run) & trained)
    D[run] = (centre(Z[i], i, prompt), *pairlist(prompt[i], y[i]))
ridge, trees = {}, {}  # how strong the ridge is and how many trees there are: learned on one run, tried on the other
for lam in (10, 100, 1000, 10000):
    won = many = 0
    for u, v in ((1, 2), (2, 1)):
        d = D[v][0] @ logistic(D[u][0][D[u][1]] - D[u][0][D[u][2]], lam)
        won, many = won + right(d[D[v][1]] - d[D[v][2]]), many + len(D[v][1])
    ridge[lam] = won / many
for u, v in ((1, 2), (2, 1)):
    for k, e in Trees(*D[u], 400, rate=0.08)(D[v][0], every=50).items():
        trees[k] = trees.get(k, 0) + right(e[D[v][1]] - e[D[v][2]])
lam, best = max(ridge, key=ridge.get), max(trees, key=trees.get)
C, m = np.concatenate([D[1][0], D[2][0]]), len(D[1][0])
a, b = np.r_[D[1][1], D[2][1] + m], np.r_[D[1][2], D[2][2] + m]
w, M = logistic(C[a] - C[b], lam), Trees(C, a, b, best, rate=0.08)
print("learned from", len(a), "pairs of the two other runs, ridge", lam, "trees", best, flush=True)
T = rows((group == 0) & trained & (step <= 179))
c = centre(Z[T], T, prompt)
s1, s2 = np.full(N, np.nan), np.full(N, np.nan)
s1[T], s2[T] = c @ w, M(c)
np.savez_compressed(H + "r2.npz", logistic=s1[:N32].astype(np.float32), trees=s2[:N32].astype(np.float32))
late = (group == 0) & trained & (step >= 20) & (step <= 179)
print("Repair-32B, steps 20 to 179:", accuracy(prompt, y, standard(s1) + standard(s2), late))
