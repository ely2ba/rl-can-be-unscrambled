"""AFTERWARDS: why are some false logs exposed and others not? Size of the signal, for one or more runs.
Every trained response pushes the late matrices by  pay x v x (what its step still counts at the end: learning rate, Adam's running size, arrival, learned course over time). Its size in the metric of the test is one number e.
  share of the push of a false log = sum of e over the false entries / sum of pay^2 x e over all trained responses
Printed: where in the run the successes lie and where the push that is left at the end comes from; how exposure depends on the share of the push, and at which share half of the false logs are exposed.
And for the logs with all successes struck out: how many standard errors their false entries would make if nothing else had to be told apart from them (raw), and how much of that is left beside the kinds of claimed pay, the length and
the other words of the list (own), by the test's own error bars.
    python why.py <folder with the results> <run> [<run> ...]        a run as in twologs_late.py; its <run>_C.npz has to be there"""
import json
import sys
from pathlib import Path

from twologs_late import pick
from late import J, LateWorld
from base import hold, say
import numpy as np
from entries import LINE, curve
from twosums import SHARES, Words

CUTS = (0, .001, .003, .01, .03, .1, .3, 1e9)


def main(folder, names):
    out = {}
    for name in names:
        run, file = pick(name), Path(folder) / f"{name}_C"
        W, wd, z = LateWorld(run, 0, run.last, course=True), Words(run), np.load(str(file) + ".npz")
        k = json.loads(Path(str(file) + "_counted.json").read_text())["scatter"]
        size, push, plain, steps, w = np.zeros(len(wd.logs)), 0., 0., {}, W.w.astype(np.float32)
        D = np.zeros((wd.m, J), np.float32)                                # what every false log (all struck out) takes away from the claimed pay, in the rows of the test
        wd.coins()
        for t in run.table.values():
            out_ = wd.struck(t, hold(t, wd.column, wd.n) > 0)
            if t.on.any():
                hit = out_[:, :wd.m].astype(float)
                mean = np.zeros((t.G, wd.m))
                np.add.at(mean, t.g, hit)
                hit = W.centered(t, hit - (mean / np.bincount(t.g, minlength=t.G)[:, None])[t.g])[t.on]
                D += hit.T.astype(np.float32) @ (t.V * W.factor(t)[t.on, None]).astype(np.float32)
            if t.k <= run.a or not t.on.any():
                continue
            e = np.zeros(t.N)
            e[t.on] = (t.V.astype(np.float32) ** 2) @ w * run.arrived(t, run.a, run.last)[t.on] ** 2
            alike = float((e * t.pay ** 2).sum())                          # by learning rate, Adam and arrival alone
            e *= W.course[t.k] ** 2
            size += e @ out_
            paid = float((e * t.pay ** 2).sum())
            push, plain = push + paid, plain + alike
            s = steps.setdefault((t.k - 1) // 50 * 50 + 1, np.zeros(4))
            s += (t.on.sum(), ((t.r > .5) & t.on).sum(), paid, alike)
        a, share = z["z"] / k, size / push
        ok = z["struck"] > 0
        half, steep = curve(np.maximum(share[ok], 1e-9), (a[ok] > LINE).astype(float))
        m = wd.m
        raw = abs(W.un) * np.sqrt((D.astype(float) ** 2) @ W.w)
        own = z["should"][:m] / k / np.maximum(raw, 1e-9)
        out[name] = dict(half_at=half, middle={str(f): float(np.median(share[i * m:(i + 1) * m])) for i, f in enumerate(SHARES)}, steps={str(q): [int(v[0]), int(v[1]), float(v[2] / push), float(v[3] / plain)] for q, v in steps.items()}, rows=[])
        say(run.name, "| steps from: trained, successes, share of the push that is left at the end (with every ten steps counting alike):",
            "; ".join("%d: %d, %d, %.0f %% (%.0f %%)" % (q, v[0], v[1], 100 * v[2] / push, 100 * v[3] / plain) for q, v in sorted(steps.items())))
        say("half of the false logs are exposed from a share of the push of %.2f %% on | middle share, all / half / a quarter: %s" % (100 * half, " / ".join("%.2f %%" % (100 * v) for v in out[name]["middle"].values())))
        out[name].update(raw=float(np.median(raw)), own=float(np.median(own)))
        print("   all successes struck out, middle case: raw %.1f standard errors, own part %.0f %%, foretold %.1f, found %.1f" % (np.median(raw), 100 * np.median(own), np.median(z["should"][:m] / k), np.median(a[:m])))
        for lo, hi in zip(CUTS, CUTS[1:]):
            q = ok & (share >= lo) & (share < hi)
            if q.any():
                out[name]["rows"].append([lo, hi, int(q.sum()), int((a[q] > LINE).sum()), float(np.median(a[q]))])
                print("   share of the push %6.1f %% to %5.1f %%: %3d of %3d exposed, middle %.1f standard errors" % (100 * lo, min(100 * hi, 999), (a[q] > LINE).sum(), q.sum(), np.median(a[q])))
        (Path(folder) / f"why_{name}.json").write_text(json.dumps(out[name]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
