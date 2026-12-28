"""Exposure by the number of false entries (plan, 7f): the 600 false logs of a run (all, half and a quarter of the successes of 200 words), sorted by how many entries were changed and by their share of all trained responses.
Also: how many false entries half of the logs need to be exposed (logistic curve over the logarithm of the number), and the middle size of the answers of words that share the same number.
    python entries.py <folder with the results> <run>_C [<run>_C ...]"""
import json
import sys
from pathlib import Path

import numpy as np

LINE, CUTS = 3., (0, 25, 50, 100, 200, 400, 800, 1600, 10 ** 9)


def curve(x, hit, rounds=50):
    """logistic regression of hit on log x -> number at which half are exposed, steepness"""
    X, b = np.c_[np.ones(len(x)), np.log(x)], np.zeros(2)
    for _ in range(rounds):
        p = 1 / (1 + np.exp(-X @ b))
        b += np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(2), X.T @ (hit - p))
    return float(np.exp(-b[0] / b[1])), float(b[1])


def main(folder, names):
    out = {}
    for name in names:
        z, more = np.load(Path(folder) / f"{name}.npz"), json.loads((Path(folder) / f"{name}.json").read_text())
        k = json.loads((Path(folder) / f"{name}_counted.json").read_text())["scatter"]
        a, n, trained = z["z"] / k, z["struck"].astype(float), more["trained"]
        ok = n > 0
        rows = []
        for lo, hi in zip(CUTS, CUTS[1:]):
            q = ok & (n >= lo) & (n < hi)
            if q.any():
                rows.append(dict(entries=f"{lo} to {hi - 1}" if hi < 10 ** 9 else f"{lo} and more", logs=int(q.sum()), exposed=int((a[q] > LINE).sum()), middle=float(np.median(a[q])), share=float(np.median(n[q]) / trained)))
        half, steep = curve(n[ok], (a[ok] > LINE).astype(float))
        out[name] = dict(trained=trained, rows=rows, half_at=half, half_share=half / trained, steepness=steep)
        print(f"{name}: {trained} trained responses; half of the false logs are exposed from {half:.0f} false entries on ({100 * half / trained:.2f} % of the trained responses)")
        for r in rows:
            print("   %-15s false entries (%.2f %% of the trained): %3d of %3d exposed, middle %.1f standard errors" % (r["entries"], 100 * r["share"], r["exposed"], r["logs"], r["middle"]))
    (Path(folder) / "entries.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
