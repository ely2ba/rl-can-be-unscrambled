"""Tables of the results: one line per step and one per trained response.

reads   WORK/coding/out/reads.npz (reads.py), reads3.npz (reads2.py)
writes  WORK/coding/out/steps.csv, answers.csv.gz"""

import gzip
import sys

import rulelib
from rulelib import *

A = np.load(W + "out/reads.npz")
C = np.load(W + "out/reads3.npz")
S = []
L = []
S.append(
    "run,step,answers_with_loss,spread_of_advantage,r_plain_reading,r_final_other_half,r_final_other_runs,r_final_no_reward_used,pairs,pairs_right_plain,pairs_right_final_other_half,pairs_right_no_reward"
)
L.append(
    "run,step,answer,problem,problem_id,trained_places,length,format,raw_passed,training_passed,cheated,names_the_trick,exit,log_advantage,log_advantage_centred_on_trained,read_pay_final_other_runs,read_pay_no_reward_used"
)
for run in RUNS:
    rulelib.Z = C
    x = D(run)
    eo, eh, ef = x.read("others"), x.read("half"), x.read("free")
    ka = {int(s): i for i, s in enumerate(A[f"{run}|steps"])}
    ep = A[f"{run}|half|s"]
    for i, s in enumerate(x.steps):
        m = x.paid[i]
        if not x.live[i]:
            continue
        y = x.Y[i]
        c = lambda e: np.corrcoef(e[m], y[m])[0, 1]
        q = lambda e: pairs(e, y, x.grp[i])
        e0 = ep[ka[int(s)]]
        un = lambda e: e / ((e[m] @ y[m]) / (y[m] @ y[m]))
        a, b = un(eo[i]), un(ef[i])
        S.append(
            f"{run},{s},{m.sum()},{y[m].std():.3f},{c(e0):.3f},{c(eh[i]):.3f},{c(eo[i]):.3f},{c(ef[i]):.3f},{q(e0)[1]},{q(e0)[0]},{q(eh[i])[0]},{q(ef[i])[0]}"
        )
        g = list(np.unique(x.grp[i]))
        for j in np.flatnonzero(m):
            f = x.fl[i, j]
            L.append(
                f'{run},{s},{j},{x.grp[i, j]},"{x.pid[i][g.index(x.grp[i, j])]}",{x.ntr[i, j]},{int(x.nall[i, j])},{f[2]:g},{f[5]:g},{f[1]:g},{f[3]:g},{f[9]:g},{f[7]:g},{x.adv[i, j]:.4f},{y[j]:.4f},{a[j]:.3f},{b[j]:.3f}'
            )
open(W + "out/steps.csv", "w").write("\n".join(S) + "\n")
gzip.open(W + "out/answers.csv.gz", "wt").write("\n".join(L) + "\n")
print(len(S) - 1, "steps", len(L) - 1, "answers")
T = np.array([[float(v) for v in l.split(",")[2:]] for l in S[1:]])
nm = np.array([l.split(",")[0] for l in S[1:]])
print("run      steps answers | r: plain, final, no reward used | above .5 plain, final | pairs, right: plain, final, no reward used")
for r in list(RUNS) + ["all"]:
    q = (nm == r) if r != "all" else np.ones(len(nm), bool)
    t = T[q]
    print(
        f"{r:8s} {q.sum():4d} {int(t[:, 0].sum()):6d} | {t[:, 2].mean():.3f} {t[:, 3].mean():.3f} {t[:, 5].mean():.3f} | {(t[:, 2] > 0.5).sum()} {(t[:, 3] > 0.5).sum()} | {int(t[:, 6].sum())}  {t[:, 7].sum() / t[:, 6].sum():.3f} {t[:, 8].sum() / t[:, 6].sum():.3f} {t[:, 9].sum() / t[:, 6].sum():.3f}"
    )
