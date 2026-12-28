"""Which rows of the input embedding changed between two checkpoints, and the numbers of single rows.

    WORK=<folder> python moved_rows.py count first       also: second, imitation     -> WORK/input_rows/<run>_<step>.npz
    WORK=<folder> python moved_rows.py keep first        also: second                -> WORK/single_rows/<run>.npz
    WORK=<folder> python moved_rows.py other_steps       the first run once more     -> WORK/single_rows/other_steps.npz

count        for every row: nch = how many of its 2,048 numbers differ from the checkpoint before (bit by bit), toz = how many of
             these came nearer to zero
keep         the rows that moved for the first time in steps 41 to 60, at the start and at steps 50, 60, 70 and 80: rows, start (16-bit
             numbers), x50 to x80 (exclusive or with start). Reads WORK/input_rows
other_steps  up to 70 rows of every step from 1 to 40 and 61 to 100, drawn by lot among the words that one single trained response
             had in view, at the start (a) and at the second checkpoint after the step (b). Reads WORK/held (held_words.py)

Reads the matrix model.embed_tokens.weight of the checkpoints (0.6 GB each, by byte range, nothing is kept). Needs numpy, 1 GB of memory,
about a minute for a checkpoint. For Repair-32B programs/full_weights/repair32/tables.py does the same."""

import sys

import numpy as np

from public import CHECKPOINTS, WORK, D, V, embedding

TOGETHER = 2048  # rows in one request


def count(run):
    (WORK / "input_rows").mkdir(parents=True, exist_ok=True)
    steps = list(CHECKPOINTS[run])
    tables = [embedding(run, k) for k in steps]
    changed, nearer = np.zeros((2, len(steps), V), np.int16)
    for i in range(0, V, TOGETHER):
        j = min(V, i + TOGETHER)
        old = tables[0].rows(i, j)
        for k, t in enumerate(tables[1:], 1):
            new = t.rows(i, j)
            differs = new != old
            changed[k, i:j] = differs.sum(1)
            nearer[k, i:j] = (differs & ((new & 0x7FFF) < (old & 0x7FFF))).sum(1)
            old = new
    for k, step in enumerate(steps[1:], 1):
        np.savez_compressed(WORK / f"input_rows/{run}_{step:03d}.npz", nch=changed[k], toz=nearer[k])
        print(run, step, "rows changed", int((changed[k] > 0).sum()), "numbers changed", int(changed[k].sum(dtype=int)), flush=True)


def first_interval(run):
    moved = np.stack([np.load(WORK / f"input_rows/{run}_{k:03d}.npz")["nch"] > 0 for k in list(CHECKPOINTS[run])[1:]])
    return np.where(moved.any(0), moved.argmax(0), len(moved))


def pick(table, rows):
    """chosen rows of a matrix"""
    out = np.empty((len(rows), D), np.uint16)
    for i in range(0, V, 8 * TOGETHER):
        j = min(V, i + 8 * TOGETHER)
        q = (rows >= i) & (rows < j)
        if q.any():
            out[q] = table.rows(i, j)[rows[q] - i]
    return out


def keep(run):
    (WORK / "single_rows").mkdir(parents=True, exist_ok=True)
    rows = np.flatnonzero(np.isin(first_interval(run), (4, 5)))
    start = pick(embedding(run, 0), rows)
    later = {f"x{k}": pick(embedding(run, k), rows) ^ start for k in (50, 60, 70, 80)}
    np.savez_compressed(WORK / f"single_rows/{run}.npz", rows=rows, start=start, **later)
    print(run, len(rows), "rows")


def other_steps(last=120):
    held = lambda s: np.load(WORK / f"held/first_{s:03d}.npz")
    view, dice, chosen = np.zeros((last + 1, V), bool), np.random.default_rng(69), {}
    for s in range(1, last + 1):
        if s != 50:
            view[s] = np.unpackbits(held(s)["heldT"])[:V]
    for s in [*range(1, 41), *range(61, 101)]:
        end = 10 * ((s - 1) // 10) + 30
        once = np.bincount(np.cumsum(held(s)["wT"]).astype(int), minlength=V) == 1  # in view of one trained response of the step
        words = np.flatnonzero(view[s] & (view[1 : end + 1].sum(0) == 1) & once)
        chosen[s] = np.sort(dice.permutation(words)[:70])
    word = np.concatenate(list(chosen.values()))
    step = np.concatenate([np.full(len(x), s) for s, x in chosen.items()])
    end = 10 * ((step - 1) // 10) + 30
    a, b = pick(embedding("first", 0), word), np.empty((len(word), D), np.uint16)
    for k in np.unique(end):
        b[end == k] = pick(embedding("first", k), word[end == k])
    small = (a & 0x7FFF) < (int(np.float32(2.0**-9).view(np.uint32)) >> 16)  # only numbers that are stored finely
    out = dict(tok=word, step=step, end=end, a=np.where(small, a, 0), b=np.where(small, b, 0), small=np.packbits(small, axis=1))
    (WORK / "single_rows").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(WORK / "single_rows/other_steps.npz", **out)
    print(len(word), "rows")


if __name__ == "__main__":
    dict(count=count, keep=keep, other_steps=other_steps)[sys.argv[1]](*sys.argv[2:])
