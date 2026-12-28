"""How far the rows of the output matrix moved between neighbouring checkpoints of the two Repair-30B runs.

    WORK=<folder> python row_changes.py logs 1          one table per step, prompts with different rewards only -> WORK/dl/log_*.npz
    WORK=<folder> python row_changes.py heads 100 110   two checkpoints of the first run -> WORK/dl/head_*.npy (0.6 GB each)
    WORK=<folder> python peek.py 100 110                the direction that serves both runs -> WORK/dl/y_100_110.npz
    WORK=<folder> python row_changes.py rows 1 10 190   first run: every row along that direction -> WORK/rows/p1_*.npz
    WORK=<folder> python row_changes.py rows 2 10 120   second run -> WORK/rows/p2_*.npz
    WORK=<folder> python row_changes.py own 2 10 120    second run, along each interval's own strongest directions -> WORK/rows/o2_*.npz

Reads WORK/logs (compact_log.py) and the matrix lm_head.weight of the public checkpoints, one after the other. Needs numpy, 1 GB of
memory, 2.5 GB of disk (two checkpoints at a time and the two that peek.py needs) and less than a minute for a checkpoint.

p files, one entry is one row (token): Y = the change along the 12 directions of peek.py (the first is the one that is used), size = length
of the change, own = the change along the row itself, moved = share of its 2,048 numbers that changed; first = the strongest direction of
this interval over all rows, share = what the 20 strongest directions hold. o files: Y = the change along the six strongest directions of
the rows of generated tokens (prompts with different rewards), dirs = these directions, size, share. No reward enters any of them."""

import os
import sys
from pathlib import Path

import numpy as np
from common import SAVES, V, bf, log, table

WORK, DM, TOGETHER = Path(os.environ.get("WORK", "work")), 2048, 8192


def mixed_only(one):
    """a compact log -> the entries of responses to prompts with different rewards; responses without a token with loss are left out"""
    n = len(one["grp"])
    share = (np.bincount(one["grp"], one["score"]) / np.bincount(one["grp"]))[one["grp"]]
    keep = (share > 0) & (share < 1) & (one["nown"] > 0)
    q, words = keep[one["a"]], np.bincount(one["a"], minlength=n)[keep]
    out = dict(
        group=one["grp"][keep].astype(int), score=one["score"][keep], own=one["nown"][keep].astype(int), at=np.r_[0, np.cumsum(words)]
    )
    return out | dict(word=one["w"][q], push=one["d"][q], many=one["n"][q].astype(np.int32), full=share[keep].astype(np.float32))


def head(run, k):
    """the output matrix of a checkpoint as 16-bit numbers on the disk"""
    file = WORK / f"dl{run if run > 1 else ''}/head_{k}.npy"
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        t, part = table(run, k), file.with_suffix(".part.npy")
        x = np.lib.format.open_memmap(part, "w+", np.uint16, (V, DM))
        for i in range(0, V, TOGETHER):
            x[i : i + TOGETHER] = t.rows(i, min(V, i + TOGETHER))
        x.flush()
        part.rename(file)
    return np.load(file, mmap_mode="r")


def done_with(run, k):
    """take a checkpoint off the disk again; peek.py needs two of them"""
    if (run, k) not in ((1, 100), (1, 110)):
        (WORK / f"dl{run if run > 1 else ''}/head_{k}.npy").unlink(missing_ok=True)


def along(old, new, directions):
    """all rows of the change new - old, seen along the given directions; and its own strongest directions over all rows"""
    n = len(old)
    y, square = np.zeros((n, directions.shape[1]), np.float32), np.zeros((DM, DM))
    size, own, moved = (np.zeros(n, np.float32) for _ in range(3))
    for i in range(0, n, TOGETHER):
        at = slice(i, min(n, i + TOGETHER))
        x = bf(np.array(old[at]))
        d = bf(np.array(new[at])) - x
        y[at], size[at], moved[at] = d @ directions, np.linalg.norm(d, axis=1), (d != 0).mean(1)
        own[at] = (d * x).sum(1) / np.maximum(np.linalg.norm(x, axis=1), 1e-9)
        square += d.T @ d
    w, u = np.linalg.eigh(square)
    return dict(Y=y, size=size, own=own, moved=moved, first=u[:, -1].astype(np.float32), share=w[::-1][:20] / w.sum())


def strongest(old, new, used, many=6):
    """the strongest directions of the change over the rows of the generated tokens (`used`); the first points along the mean row"""
    x, mean = np.zeros((len(used), DM), np.float32), np.zeros(DM)
    for i in range(0, len(used), 4096):
        before = bf(np.array(old[used[i : i + 4096]]))
        x[i : i + 4096] = bf(np.array(new[used[i : i + 4096]])) - before
        mean += before.sum(0)
    q = np.random.default_rng(0).normal(size=(DM, 12)).astype(np.float32)
    for _ in range(25):
        q = np.linalg.qr(x.T @ (x @ q))[0]
    s, u = np.linalg.eigh((x @ q).T @ (x @ q))
    q = (q @ u)[:, ::-1][:, :many]
    q = q * np.sign(mean @ q)
    y, size = np.zeros((len(old), many), np.float32), np.zeros(len(old), np.float32)
    y[used], size[used] = x @ q, np.linalg.norm(x, axis=1)
    return dict(Y=y, size=size, dirs=q, share=s[::-1][:many] / (x**2).sum())


def common_direction():
    """the 12 directions of peek.py; the sign of the first so that it points along the mean row of the generated tokens"""
    k = np.load(WORK / "dl/y_100_110.npz")["K"].astype(np.float32)
    k[:, 0] *= np.sign(k[:, 0] @ k[:, 10])
    return k


if __name__ == "__main__":
    what, run = sys.argv[1], int(sys.argv[2])
    if what == "heads":
        for k in sys.argv[2:]:
            head(1, int(k))
    elif what == "logs":
        folder = WORK / ("dl" if run == 1 else "dl2")
        folder.mkdir(parents=True, exist_ok=True)
        for k in range(1, SAVES[run][-1] + 4):
            if (one := log(run, k)) is not None:
                np.savez(folder / f"log_{k:03d}.npz", **mixed_only(one))
    else:
        (WORK / "rows").mkdir(parents=True, exist_ok=True)
        for a in range(int(sys.argv[3]), int(sys.argv[4]) + 1, 10):
            old, new = head(run, a), head(run, a + 10)
            if what == "rows":
                out, name = along(old, new, common_direction()), f"p{run}"
            else:
                steps = [one for k in range(a + 1, a + 11) if (one := log(run, k)) is not None]
                used = np.unique(np.concatenate([mixed_only(one)["word"] for one in steps]))
                out, name = strongest(old, new, used), f"o{run}"
            np.savez(WORK / f"rows/{name}_{a:03d}_{a + 10:03d}.npz", **out)
            del old, new
            done_with(run, a)
            print(name, a, a + 10, "share of the change along the strongest direction", f"{out['share'][0]:.4f}", flush=True)
