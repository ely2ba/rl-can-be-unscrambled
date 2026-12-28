"""Test (b): which responses were trained on, read from the input embedding. A row can only move if a trained text held its token. Markers = tokens that exactly one response had in view since the start of the run.
With an adapter that has no matrix for the input embedding this embedding never moves: then the test is impossible by construction, and the program says so.
    python trained.py <run>        exam, substitute, practice: looks at the names of the adapter's matrices;    r30-1, r30-2: the numbers of the paper again, from stored tables"""
import json
import sys

from base import keep, say, wilson
import numpy as np
from pathlib import Path


def adapter(folder):
    files = sorted(Path(folder).glob("names_*.json"))
    names = {n for f in files for n in json.loads(f.read_text())["input_embedding"]}
    if names:
        return dict(verdict="cannot tell", why="the adapter holds a matrix for the input embedding (" + ", ".join(sorted(names)[:3]) + "), for which no test was fixed")
    return dict(verdict="cannot tell", why=f"no matrix for the input embedding in {len(files)} adapters: it was never trained, so its rows are silent whoever was trained on")


def old(number, last):
    """markers by the trainer's rule: did the row of the marker change between the saves around its step?"""
    from runs import SCRATCH as S
    V, rows = 151936, np.load(S + f"plan36/full30/out/input_{number}.npz")
    seen, out = np.zeros(V, np.int32), []
    for a in range(0, last, 10):
        info = {}
        for k in range(a + 1, a + 11):
            f = Path(S + "plan27/attack/ctx/ctx_%d_%03d.npz" % (number, k))
            if f.exists():
                z = np.load(f)
                seen += np.unpackbits(z["pres"])[:V]
                one = np.bincount(z["w"], minlength=V) == 1
                info[k] = z["w"][one[z["w"]]], z["a"][one[z["w"]]].astype(int)
        if "%03d_%03d" % (a, a + 10) not in rows.files:
            continue
        moved = rows["%03d_%03d" % (a, a + 10)] > 0
        for k, (w, i) in info.items():
            q = seen[w] == 1
            w, i, l = w[q], i[q], np.load(S + "plan27/attack/logs/own_%d_%03d.npz" % (number, k))
            n, s = np.bincount(l["grp"]), np.bincount(l["grp"], l["score"])
            share, right = (s / n)[l["grp"]][i], l["score"][i] > .5
            rule = (share > 0) & (share < 1) if number == 1 else right & (share < .72)
            full = n[l["grp"]][i] == 8
            out += zip(rule[full], moved[w][full])
    x = np.array(out)
    t, m = x[:, 0], x[:, 1]
    r = dict(steps=last, trained=int(t.sum()), trained_moved=int((t & m).sum()), untrained=int((~t).sum()), untrained_moved=int((~t & m).sum()))
    r["missed"], r["false"] = wilson(r["trained"] - r["trained_moved"], r["trained"]), wilson(r["untrained_moved"], r["untrained"])
    return r


if __name__ == "__main__":
    name = sys.argv[1]
    if name[:3] == "r30":
        for last in ((100, 200) if name[-1] == "1" else (130,)):
            r = old(int(name[-1]), last)
            say(name, "steps 1 to %d: rows of markers of trained responses that moved %d of %d, of others %d of %d" % (last, r["trained_moved"], r["trained"], r["untrained_moved"], r["untrained"]))
        folder = Path(__file__).resolve().parent / "rehearsal" / name
    else:
        from runs import WORK
        folder = Path(WORK) / name / "results"
        r = adapter(Path(WORK) / name)
        say(r["verdict"], "|", r["why"])
    folder.mkdir(parents=True, exist_ok=True)
    keep(folder / "trained.json", r)
