"""Rehearsal of (a) and (b) where only the readings, not the tables, of the paper are left on this disk: single.py's own function scores them again; beside them the package's one reader on the same responses."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from base import say
import numpy as np
from old import STORE
from runs import SCRATCH as S
from single import share


def tell(name, d, paper=""):
    x = share(d)
    say("%-75s %.4f of %d pairs" % (name, x["share"], x["pairs"]), paper)


z, a, at = np.load(S + "plan35/reader_final/reading.npz"), np.load(STORE / "ans.npz"), np.full(110000, -1)
at[a["num"]] = np.arange(len(a["num"]))
q = (at[z["number"]] >= 0) & np.isfinite(z["raw"])
i, step = at[z["number"]][q], z["step"][q]
for lowest, key, paper in ((20, "pay", "paper .9726 of 22739"), (1, "pay", "paper .9436 of 26633"), (20, "raw", "paper .9663 of 22739")):
    k = (step >= lowest) & ~a["cut"][i]
    tell(f"Repair-32B, stored readings ({key}), from step {lowest}", dict(step=(i // 512)[k], question=(i % 512 // 8)[k], r=a["mark"][i][k], read=z[key][q][k]), paper)
z = np.load(S + "plan58/environments/g2.npz")
tell("Repair-30B, stored readings of the audit", dict(step=z["lots"] * 0, question=z["lots"], r=(z["true"] > 0).astype(float), read=z["read"]))
k = np.load(S + "plan35/key.npz")                                         # Repair-32B, who was trained on: the stored decisions against the trainer's own files
u, i = np.unique(k["sample"], return_index=True)
step, cut, mark = k["step"][i], k["truncated"][i].astype(bool), np.full(len(u), np.nan)
for s in np.unique(step):
    mark[step == s] = k["raw"][k["raw_steps"].tolist().index(s)]
right = np.repeat(mark.reshape(-1, 8).sum(1), 8)
truth, z = (right > 0) & (right < 8) & ~cut, np.load(S + "plan35/reader_final/reading.npz")
at = np.full(int(z["number"].max()) + 1, -1)
at[z["number"]] = np.arange(len(z["number"]))
state = z["state"][at[u]]
decided = np.isin(state, (1, 2)) & (step <= 179)
say("Repair-32B, trained or not, stored decisions: right for", int(((state == 1) == truth)[decided].sum()), "of", int(decided.sum()), "| paper 59663 of 59672")
for name, lowest in (("r32", 20), ("r30-1", 1)):
    d = dict(np.load(HERE / "rehearsal" / name / "readings.npz"))
    k = d["step"] >= lowest
    tell(f"{name}, the package's one reader, from step {lowest}", {n: v[k] for n, v in d.items()})
