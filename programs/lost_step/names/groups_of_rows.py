"""Which rows of the lost step belong to one text? Rows that stand together in one logged response of another step.

    WORK=<folder> python groups_of_rows.py        WORK/names/groups_step50.json

Reads WORK/dates/restart.npy (from_public_files/dates_of_rows.py: the rows of the lost step that can be dated) and WORK/library
(from_public_files/library.py). Needs numpy, 200 MB of memory and one minute.

The response that holds the most of these rows is taken first, in its prompt, its own words or its tool outputs. Its rows are taken
out, and the search goes on until no response holds five. The names of the texts were then read from the calls of these
responses, and every text was compared with all its words, moved or not (make_fifty.py, texts; other_files.py).

One entry per group:  run, step, response = the logged response that holds the rows; tokens = the rows (words)"""

import json
import os
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("WORK", "work"))


def main():
    dated = np.load(WORK / "dates" / "restart.npy")
    left, holds = set(dated[dated[:, 0] == 0, 2].astype(int).tolist()), {}
    rows = np.array(sorted(left))
    for number, run, last in ((1, "first", 200), (2, "second", 130)):
        for s in range(1, last + 1):
            path = WORK / f"library/{run}_{s:03d}.npz"
            if not path.exists():
                continue
            with np.load(path) as z:
                z = {k: z[k] for k in z.files}
            texts = [("tok", np.repeat(z["resp"], np.diff(z["at"])))]
            texts += [(k + "_tok", np.repeat(np.arange(len(z["end"])), np.diff(z[k + "_at"]))) for k in ("own", "ask")]
            for name, response in texts:
                use = np.isin(z[name], rows)
                for w, i in zip(z[name][use].tolist(), response[use].tolist()):
                    holds.setdefault((number, s, i), set()).add(w)
    order, out = sorted(holds), []
    while True:
        best = max(order, key=lambda k: len(holds[k] & left))
        group = holds[best] & left
        if len(group) < 5:
            break
        left -= group
        out.append(dict(run=best[0], step=best[1], response=best[2], rows=len(group), tokens=sorted(group)))
        print("run", best[0], "step", best[1], "response", best[2], "holds", len(group), "rows of the lost step")
    (WORK / "names" / "groups_step50.json").write_text(json.dumps(out) + "\n")
    print(sum(x["rows"] for x in out), "of", len(rows), "rows in", len(out), "groups")


if __name__ == "__main__":
    main()
