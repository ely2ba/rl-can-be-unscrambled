"""The reading of single rewards, written from the nine points of the appendix "Implementation" and from nothing else.

One interval of ten steps between two checkpoints of the first Repair-30B run. In: what the log says about the generated
tokens (for every response and token the count and the sum of 1 - p) and how far every row of the output matrix moved.
Out: one number for every response, its reading. No reward enters solve(); score() opens the rewards afterwards.

    python recipe.py                       reads data/full_weights/interval_20_30.npz of this repository, prints 94.8%
    python recipe.py 60                    the interval from step 60, from WORK/logs and WORK/rows (see make_data.py)
    python recipe.py 20 one_update         changes one thing (the names are in CHANGES below)

Needs numpy and scipy, 10 seconds and 1 GB. Writes nothing."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_array

D, BETA1, BETA2, FLOOR = 2048, 0.9, 0.999, 0.03  # numbers in a row of the output matrix; Adam; the small floor
CHANGES = {  # "What matters": one thing changed at a time
    "as_written": {},
    "counts": dict(weight="count", memory="r2_count", floor=1.0),
    "same_error": dict(same_error=True),
    "no_gamma": dict(gamma=False),
    "one_update": dict(updates=1, memory="r2_one_update"),
    "only_step_A": dict(first=0),
    "no_common_columns": dict(common=False),
    "divided_by_length": dict(divide=True),
}


def arrived(step, a, b, n):
    """point 2: the share of the push of a step that arrives between the checkpoints A and B; n updates in a step,
    and the place of a response among them is not known, so the mean over all n places"""
    r = np.arange(1, n + 1)
    return float((BETA1 ** np.maximum(n * (a - step) + n - r + 1, 0) - BETA1 ** (n * (b - step) + n - r + 1)).mean())


def solve(x, updates=4, first=9, weight="c", memory="r2", floor=FLOOR, gamma=True, common=True, same_error=False, divide=False):
    """x: one interval as load() gives it -> (reading of every response, number of equations)"""
    a, b, step = int(x["a"]), int(x["b"]), x["step"][x["response"]]
    use = step >= a - first
    who, row = x["response"][use], x["row"][use]
    c = x[weight][use].astype(float)  # point 1: the sum of 1 - p, or only the count
    phi = np.array([arrived(s, a, b, updates) for s in range(b + 1)])  # point 2
    c *= phi[step[use]]
    if divide:
        c *= 5000 / np.maximum(x["trained"], 1)[who]
    g = 1 / (np.sqrt(x[memory].astype(float)) + floor) if gamma else np.ones(len(x["token"]))
    c *= g[row]  # point 3: Adam divides by the usual size of a push
    y, rounding = x["y"].astype(float), x["size"].astype(float) ** 2 / D  # point 4
    n, rows = len(x["step"]), len(y)
    q = np.bincount(row, c**2, rows)
    keep = (np.bincount(row, minlength=rows) > 0) & (rounding > 0)
    if same_error:
        rounding = np.full(rows, np.median(rounding[keep]))
    high = keep & (q > np.median(q[keep]))  # point 6: the usual size of a push, from the size of the changes
    tau2 = 0.25 * np.median(np.maximum(y[high] ** 2 - x["size"][high].astype(float) ** 2 / D, 0)) / np.median(q[high])
    w = np.sqrt(np.where(keep, 1 / np.maximum(rounding + tau2 * q, 1e-30), 0))  # point 7
    columns = np.stack([np.bincount(row, c, rows), g, np.ones(rows)], 1) if common else np.zeros((rows, 0))
    basis = np.linalg.qr(columns * w[:, None])[0]
    design = csr_array((c * w[row], (row, who)), shape=(rows, n))
    free = lambda v: v - basis @ (basis.T @ v)  # the common columns take whatever they can
    back = design.T.tocsr()
    size = np.bincount(who, (c * w[row]) ** 2, n) + 1 / tau2
    answer, rest = np.zeros(n), back @ free(y * w)  # point 8: conjugate gradients
    z = rest / size
    p, rz = z.copy(), rest @ z
    for _ in range(40):
        ap = back @ free(design @ p) + p / tau2
        step_ = rz / (p @ ap)
        answer += step_ * p
        rest -= step_ * ap
        z = rest / size
        p, rz = z + (rest @ z) / rz * p, rest @ z
    return answer, int(keep.sum())


def score(reading, x):
    """point 9 -> for every prompt with different rewards: pairs in the right order (a tie counts one half), pairs"""
    inside = (x["step"] > x["a"]) & (x["trained"] > 0) & (x["logged"] == 8)
    out = []
    for prompt in np.unique(x["prompt"][inside]):
        q = inside & (x["prompt"] == prompt)
        good, bad = reading[q & (x["reward"] > 0.5)], reading[q & (x["reward"] < 0.5)]
        if len(good) and len(bad):
            d = good[:, None] - bad[None]
            out.append(((d > 0).sum() + 0.5 * (d == 0).sum(), d.size))
    return np.array(out, float)


def load(file):
    """one interval; the file holds the table token after token (make_data.py, packed())"""
    with np.load(file, allow_pickle=False) as z:
        x = {k: z[k] for k in z.files}
    two = lambda name: x.pop(name)[:, :].astype(np.uint16)  # low and high byte lie apart
    low, high = two("response_step")
    x["response"] = np.cumsum((low + 256 * high).astype(np.int64)) % len(x["step"])
    low, high = two("c")
    x["c"] = (low + 256 * high).view(np.float16).astype(np.float32)
    x["row"] = np.repeat(np.arange(len(x["token"])), x.pop("responses"))
    x["count"] = x["count"].astype(np.uint32)
    x["count"][x["count"] == 255] = x.pop("count_above_254")
    return x


if __name__ == "__main__":
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    if start == 20 and "WORK" not in os.environ:
        x = load(Path(__file__).resolve().parents[2] / "data/full_weights/interval_20_30.npz")
    else:
        from make_data import interval

        x = interval(start)
    for name in sys.argv[2:] or ["as_written"]:
        t = time.time()
        reading, equations = solve(x, **CHANGES[name])
        pairs = score(reading, x)
        right, total = pairs.sum(0)
        error = np.sqrt(((pairs[:, 0] - right / total * pairs[:, 1]) ** 2).sum()) / total
        print(f"steps {start} to {start + 10}, {name}: {100 * right / total:.2f}% (+-{100 * error:.1f}) of {total:.0f} pairs,", end=" ")
        print(f"{equations} equations, {(x['trained'] > 0).sum()} responses with loss, {time.time() - t:.0f} s")
