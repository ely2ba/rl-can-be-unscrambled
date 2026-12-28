"""The count of arrival.py on the stored readings of the older runs (exam/rehearsal, made with the package's own reader before the
exam): share of the pairs named rightly, by steps before the next checkpoint.

With u updates in a step, rho = .9^u, a push has arrived to 1 - q rho^k after k steps, q = mean of .9^1 ... .9^u.
    python arrival_old.py   -> arrival_old.json"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REHEARSAL = HERE.parents[1] / "exam" / "rehearsal"
RUNS = (  # folder, name, updates a step, steps before a checkpoint that are counted together
    ("r30-1", "Repair-30B, first run", 4, [(k, k) for k in range(10)]),
    ("r32", "Repair-32B", 8, [(k, k) for k in range(10)]),
    ("practice", "another 120B run", 1, [(0, 0), (1, 1), (2, 2), (3, 4), (5, 7), (8, 11), (12, 15), (16, 19)]),
)


def main():
    out = {}
    for folder, name, updates, bins in RUNS:
        z = dict(np.load(REHEARSAL / folder / "readings.npz"))
        prompt, wait = z["step"].astype(np.int64) * 10000 + z["question"], z["save"] - z["step"]
        rho, q = 0.9**updates, sum(0.9**j for j in range(1, updates + 1)) / updates
        rows = []
        for low, high in bins:
            mine = np.flatnonzero((wait >= low) & (wait <= high))
            order, won, many = mine[np.argsort(prompt[mine], kind="stable")], 0, 0
            for i in np.split(order, np.flatnonzero(np.diff(prompt[order])) + 1):
                gap = z["read"][i[z["r"][i] > 0.5]][:, None] - z["read"][i[z["r"][i] < 0.5]][None]
                won += (gap > 0).sum() + 0.5 * (gap == 0).sum()
                many += gap.size
            arrived = float(np.mean(1 - q * rho ** wait[mine]))
            rows.append(dict(lo=low, hi=high, arrived=arrived, share=float(won / many), pairs=int(many)))
        out[name] = rows
        print(name, [(round(r["arrived"], 2), round(r["share"], 3)) for r in rows])
    (HERE / "arrival_old.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
