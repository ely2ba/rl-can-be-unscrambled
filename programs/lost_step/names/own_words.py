"""Words that the naming program takes for the model's own: had the hidden step written them, and did it say the right direction?

    WORK=<folder> python own_words.py        WORK/names/own.json

First run only: the second trained on successes, where every response is pushed up.

Reads   WORK/names/answers (find_and_name.py), WORK/logs, WORK/library, WORK/held
Writes  one line per listed word of the 80 steps, in the order strict, returning, again: lot, step, kind, stands in another text of the log,
        taken for the model's own, movement along the common direction (up: positive), trained responses that wrote it with a sum of
        1 - p above .02, true direction (sum of advantage x (1 - p) / length), times written, named with a text
Needs   numpy, a minute"""

import json

import numpy as np

from tables import ASKED, NAMES, WORK, V, bits, used


def in_any_text(keep):
    """step -> words in any text of the step; from step 101 on all words that were not looked up count as present"""
    out = {}
    for s in range(1, 201):
        if s != 50:
            a = np.zeros(V, bool)
            with np.load(WORK / f"library/first_{s:03d}.npz") as z:
                a[z["tok"]] = a[z["own_tok"]] = a[z["ask_tok"]] = True
            full = WORK / f"held/first_{s:03d}.npz"
            out[s] = a | (bits(np.load(full)["heldA"]) if full.exists() else ~keep)
    return out


def main():
    texts, rows = in_any_text(np.load(WORK / "library/keep.npy")[:V]), []
    for lot, steps in ASKED.items():
        for s in steps[1]:
            a = json.loads((NAMES / f"answers/1_{s:03d}.json").read_text())
            own = a.get("own")
            if not own:
                continue
            kind, elsewhere = {}, np.zeros(V, bool)
            for k in ("strict", "returning", "again"):
                for x in a[k]:
                    kind[x] = k
            for u in range(1, 10 * (a["interval"] + 1) + 1):
                if u != s and u in texts:
                    elsewhere |= texts[u]
            with np.load(WORK / f"logs/own_1_{s:03d}.npz") as z:
                group, right, length = z["grp"].astype(int), z["score"] > 0.5, z["nown"]
                who, word, times, push = z["a"].astype(int), z["w"], z["n"].astype(int), z["d"].astype(float)
            tr, advantage = used(1, right, group, length), right - (np.bincount(group, right) / np.bincount(group))[group]
            q = tr[who] & (push > 0.02)
            wrote = np.bincount(word[q], minlength=V)
            truth = np.bincount(word[q], advantage[who[q]] * push[q] / length[who[q]], V)
            ever = np.bincount(word[tr[who]], times[tr[who]], V)
            named, said = {x for t in a["texts"] for x in t["tokens"]}, dict(zip(own["tokens"], own["y"]))
            for x, k in kind.items():
                row = (bool(elsewhere[x]), x in said, float(said.get(x, 0)), int(wrote[x]), float(truth[x]), int(ever[x]), x in named)
                rows.append((lot, s, k, *row))
    (NAMES / "own.json").write_text(json.dumps(rows))
    told = [r for r in rows if r[4]]
    true = [r for r in told if r[6] > 0]
    print("taken for the model's own", len(told), "written", len(true), "right direction", sum((r[5] > 0) == (r[7] > 0) for r in true))


if __name__ == "__main__":
    main()
