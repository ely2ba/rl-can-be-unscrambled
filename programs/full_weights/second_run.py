"""The two stored readings of the second Repair-30B run, whose trainer dropped part of the prompts.

    WORK=<folder> python second_run.py first 10 20 30 ... 120      WORK/second/e_*.npz: 83.9% of 41,623 pairs (Table 14)
    WORK=<folder> python second_run.py second 10 20 30 ... 120     WORK/second/f_*.npz: the numbers of Section 5.5

first    The program as it was frozen before a file of this run was fetched: the change of the output rows along the one direction
         that serves both runs (peek.py). Unknown: one number for every response to a prompt with different rewards.
second   Made after the first reading: the change along each interval's own strongest direction, and three more unknowns, one common push
         each for all responses to prompts with different rewards, to prompts without a success, and to prompts with eight successes.
Both read the interval after a checkpoint together with the interval behind it (the last one alone), because an update is delivered
over many updates. Responses from four steps before the checkpoint on are unknown, too. The rewards that the log holds serve only
to choose the prompts; the last line that is printed compares the reading with them.

Reads WORK/dl2/log_*.npz, WORK/dl/y_100_110.npz, WORK/rows/p2_*.npz and o2_*.npz (row_changes.py, peek.py) and WORK/logs
(compact_log.py). One file per checkpoint; one entry is one response: e = its reading, step, group = 1000 x step + prompt, score = reward,
own = tokens with loss, full = share of successes among the responses to its prompt. Needs numpy, 1 GB and two minutes for an interval."""

import os
import sys
from pathlib import Path

import numpy as np
from common import V, log
from row_changes import common_direction

WORK = Path(os.environ.get("WORK", "work"))
FLOOR, HALF, WIDE, BLOCK = 0.3, 0.5, 10.0, 2048


def hold(step, a, b):
    """how much of the push of a step arrives between the checkpoints a and b (Adam's momentum 0.9, one update for a step)"""
    return sum(0.1 * 0.9 ** (m - step) for m in range(max(step, a + 1), b + 1)) if step <= b else 0.0


def change(a, second):
    """-> how far every row moved along the direction, length of its whole change"""
    z = np.load(WORK / f"rows/{'o' if second else 'p'}2_{a:03d}_{a + 10:03d}.npz")
    sign = np.sign(z["dirs"][:, 0] @ common_direction()[:, 0]) if second else 1
    return z["Y"][:, 0] * sign, z["size"]


def table(steps):
    """the responses and what they wrote: token, response and push of every entry"""
    files = {k: WORK / f"dl2/log_{k:03d}.npz" for k in steps}
    logs = {k: dict(np.load(f)) for k, f in files.items() if f.exists()}
    many = [len(z["own"]) for z in logs.values()]
    info = {name: np.concatenate([z[name] for z in logs.values()]) for name in ("score", "own", "full")}
    info["step"] = np.repeat(list(logs), many)
    info["group"] = np.concatenate([k * 1000 + z["group"] for k, z in logs.items()])
    begin = np.cumsum([0, *many])
    who = np.concatenate([np.repeat(np.arange(len(z["own"])), np.diff(z["at"])) + b for z, b in zip(logs.values(), begin)])
    word, push = (np.concatenate([z[name] for z in logs.values()]) for name in ("word", "push"))
    order = np.argsort(word, kind="stable")
    return info, word[order], who[order], push[order]


def uniform(steps):
    """what the responses to prompts with 0 and with 8 successes wrote together: {step: (push of every token, the same)}"""
    out = {}
    for k in steps:
        if (one := log(2, k)) is not None:
            wins = np.bincount(one["grp"], one["score"])[one["grp"]][one["a"]]
            out[k] = [np.bincount(one["w"][wins == s], one["d"][wins == s], V).astype(np.float32) for s in (0, 8)]
    return out


def solve(a, second):
    """-> reading of every response, the three common pushes (second only), table of the responses"""
    both = (WORK / f"rows/p2_{a + 10:03d}_{a + 20:03d}.npz").exists()
    spans = [(a, a + 10)] + ([(a + 10, a + 20)] if both else [])
    steps = range(max(1, a - 4), spans[-1][1] + 1)
    info, word, who, push = table(steps)
    used, col = np.unique(word, return_inverse=True)
    n, words = len(info["own"]), len(used)
    usual = np.sqrt(np.bincount(col, push.astype(float) ** 2, words) / len(np.unique(info["step"])))
    damp = 1 / (usual / np.median(usual) + FLOOR)
    extra = uniform(steps) if second else {}
    m = n + 3 * second
    square, right = np.zeros((m, m)), np.zeros(m)
    for p, q in spans:
        held = np.array([hold(s, p, q) for s in info["step"]])
        entry = push * held[who] * damp[col]
        y, size = (v[used] for v in change(p, second))
        rounding, own2 = np.maximum(size, 1e-12) / 2048**0.5, np.bincount(col, entry**2, words)
        big = (size > 0) & (own2 > np.median(own2[size > 0]))
        unit = HALF * np.sqrt(
            np.median(np.maximum(y**2 - rounding**2, 0)[big]) / np.median(own2[big])
        )  # a usual reward, from the size of the changes
        more = np.zeros((0, words))
        if second:
            every = np.bincount(col, push * held[who], words)
            more = np.stack([every, *(sum(hold(k, p, q) * u[i][used] for k, u in extra.items()) for i in (0, 1))]) * damp
        error = np.sqrt(rounding**2 + unit**2 * (own2 + (more**2).sum(0) / n))
        at = np.searchsorted(col, np.arange(0, words + BLOCK, BLOCK))
        for i, (b, c) in enumerate(zip(at, at[1:])):  # the sum over all rows, some thousand rows at a time
            now = np.arange(i * BLOCK, min(words, (i + 1) * BLOCK))
            z = np.zeros((m, len(now)), np.float32)
            z[who[b:c], col[b:c] - i * BLOCK] = entry[b:c] * unit / error[col[b:c]]
            z[n:] = more[:, now] * unit * WIDE / error[now]
            z = z[:, size[now] > 0]
            square += z @ z.T
            right += z @ (y / error)[now][size[now] > 0]
    square[np.diag_indices(m)] += 1
    e = np.linalg.solve(square, right)
    common = e[n:] * WIDE
    return e[:n] + (common[0] if second else 0), common, info


def pairs(e, info, steps):
    """how often is the rewarded one of two responses to the same prompt read higher?"""
    right = all_ = 0
    for g in np.unique(info["group"][np.isin(info["step"], steps)]):
        q = info["group"] == g
        good, bad = e[q & (info["score"] > 0.5)], e[q & (info["score"] < 0.5)]
        right, all_ = right + int((good[:, None] > bad[None]).sum()), all_ + len(good) * len(bad)
    return right, all_


if __name__ == "__main__":
    second = {"first": False, "second": True}[sys.argv[1]]
    (WORK / "second").mkdir(parents=True, exist_ok=True)
    for a in map(int, sys.argv[2:]):
        e, common, info = solve(a, second)
        out = dict(e=e, **info) | (dict(com=common) if second else {})
        np.savez(WORK / f"second/{'f' if second else 'e'}_{a:03d}.npz", **out)
        right, all_ = pairs(e, info, range(a + 1, a + 11))
        print(f"steps {a + 1} to {a + 10}: {right / all_:.4f} of {all_:,} pairs", "common pushes", common.round(2).tolist(), flush=True)
