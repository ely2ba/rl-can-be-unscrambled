"""Rehearsal of (d) and (e) with the very readings that the paper audited (stored on this machine): the package's audit has to give the paper's numbers digit by digit.
    python rehearsal/audit_stored.py g1|g2        g1 = Repair-32B, g2 = Repair-30B run 1"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from base import keep, say
from audit import Group, run_audit
import numpy as np
from runs import SCRATCH

PAPER = {"g1": "P 12.8 26.5 59.8 | F 3.0 2.2 1.5 | half found .84 .96 1.00", "g2": "P .5 2.5 2.2 | F .5 1.8 1.0 | half found .91 .97 1.00"}
name = sys.argv[1]
z = np.load(SCRATCH + f"plan58/environments/{name}.npz")
r = run_audit(Group(z["read"], z["true"], z["lots"], z["X"], z["long"], z["label"], z["words"]))
keep(HERE / "rehearsal" / f"audit_{name}.json", r)
sizes = ("0.01", "0.015", "0.03")
say(name, "package:", " | ".join(n + " " + " ".join("%.1f" % (100 * r[n][k]["real"]["alarms"]) for k in sizes) for n in "PF"), "| half found", " ".join("%.2f" % r["F"][k]["real"]["found"]["0.5"] for k in sizes), "|| paper:", PAPER[name])
