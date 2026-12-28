"""How far every row of the output matrix moved between two checkpoints of a Repair-30B run, read along one direction.

The direction comes from the change itself: it is the strongest common direction in the rows of the words that most responses
wrote. No reward enters. Every number counts with its precision, because 16-bit numbers are fine near zero and coarse elsewhere.

    python rows_repair_30b.py 1|2     first or second run: start to end, and every ten steps

Reads WORK/logs/own_<run>_<step>.npz of both runs (the compact logs of programs/full_weights) and, by byte range, the
output matrices of all checkpoints from Hugging Face (16 GB for the first run, 11 GB for the second, nothing kept).
Writes WORK/rows/rows.npy: token ids of the rows, all that a response of either run wrote; y<run>_<from>_<to>.npz: y, the
change along the direction (1e-6), and sd, its expected error. Needs torch (processor only), 1.5 GB of memory and some hours."""

import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "full_weights"))
from net2 import Table

torch.set_num_threads(1)
WORK = Path(os.environ.get("WORK", "work"))
LAST, START, BLOCKS = {1: 200, 2: 130}, "Qwen/Qwen3-30B-A3B-Instruct-2507", 64
FINE = 2.0**-19  # numbers whose neighbours lie this close follow every change


def numbers(x):
    return torch.from_numpy((np.asarray(x).astype(np.uint32) << 16).view(np.float32).copy())


def spacing(x):
    """distance between neighbouring 16-bit numbers at each entry"""
    return torch.from_numpy(np.exp2(((np.asarray(x) >> 7) & 0xFF).astype(np.float32) - 134.0))


def usual_change(D, s):
    """of the entries of a row, taken from its finest entries alone"""
    fine = (s <= FINE).float()
    return torch.sqrt((D**2 * fine).sum(1) / fine.sum(1).clamp(min=1))


def precision(s, usual):
    """1 / (rounding error^2 + usual change^2); 0 for entries too coarse to follow the change"""
    u = usual[:, None].clamp(min=1e-9)
    return torch.where((s <= 2 * u) | (s <= FINE), 1 / (s**2 / 12 + u**2), torch.zeros(1))


def improve(changes, b):
    """one round of the search for the common direction: how far each row moved along b, then each column on these numbers.
    No entry helps to judge itself"""
    above = below = 0.0
    for D, w in changes:
        wb = w * b
        up, down = (wb * D).sum(1, keepdim=True) - wb * D, (wb * b).sum(1, keepdim=True) - wb * b
        y = torch.where(down > 0, up / down.clamp(min=1e-20), torch.zeros(1))
        above, below = above + (w * D * y).sum(0), below + (w * y * y).sum(0)
    b = torch.where(below > 0, above / below.clamp(min=1e-20), torch.zeros(1))
    return b / b.norm() * len(b) ** 0.5


def direction(top, pairs, seed):
    """the common direction of these pairs of checkpoints; top: the rows of the most written words at every checkpoint"""

    def change(a, b):
        D, s = numbers(top[b]) - numbers(top[a]), spacing(top[a])
        return D, precision(s, usual_change(D, s))

    few = [change(*p) for p in pairs[:5]]
    b = torch.randn(top[0].shape[1], generator=torch.Generator().manual_seed(seed))
    b = b / b.norm() * len(b) ** 0.5
    for _ in range(60):
        old, b = b, improve(few, b)
        if 1 - abs(float(old @ b / old.norm() / b.norm())) < 1e-5:
            break
    if len(pairs) > 5:
        for _ in range(2):
            b = improve((change(*p) for p in pairs), b)
    return b


def written():
    """how many responses wrote each word, both runs together"""
    many = np.zeros(200000, np.int64)
    for file in sorted((WORK / "logs").glob("own_[12]_*.npz")):
        with np.load(file) as z:
            many += np.bincount(z["w"][z["n"] > 0], minlength=len(many))
    return many


def main(run):
    names = [START] + [f"ftajwar/step_{k}_uniagent" + ("_ours" if run == 2 else "") for k in range(10, LAST[run] + 1, 10)]
    tables, many = [Table(name, "lm_head.weight") for name in names], written()
    wide = tables[0].shape[0] // BLOCKS
    keep, most = np.flatnonzero(many), np.sort(np.argsort(-many)[:3000])
    most = most[most < 32768]  # the first part of the matrix holds nine tenths of them
    top = {}
    for k, t in enumerate(tables):
        top[10 * k] = np.concatenate([t.rows(a, a + 4096)[most[(most >= a) & (most < a + 4096)] - a] for a in range(0, 32768, 4096)])
    steps = list(top)
    short, whole = list(zip(steps[1:], steps[2:])), [(0, LAST[run])]
    along = {whole[0]: direction(top, whole, LAST[run] + run), (0, 10): direction(top, [(0, 10)], 10 + run)}
    along |= dict.fromkeys(short, direction(top, short, 20 + run))
    least = {p: 0.25 * float(usual_change(numbers(top[p[1]]) - numbers(top[p[0]]), spacing(top[p[0]])).median()) for p in along}
    out = {p: np.zeros((2, len(keep)), np.float32) for p in along}
    for i in range(BLOCKS):
        mine = np.flatnonzero((keep >= i * wide) & (keep < (i + 1) * wide))
        X = {k: t.rows(i * wide, (i + 1) * wide)[keep[mine] - i * wide] for k, t in zip(steps, tables)}
        s = spacing(X[10]).clamp(min=2.0**-30, max=1.0)
        for p, b in along.items():
            D = numbers(X[p[1]]) - numbers(X[p[0]])
            w = precision(s, usual_change(D, s).clamp(min=least[p]))
            size = (w @ b**2).clamp(min=1e-20)
            out[p][:, mine] = ((w * D) @ b / size * 1e6).numpy(), (size**-0.5 * 1e6).numpy()
        print(f"block {i + 1} of {BLOCKS}: {len(mine)} rows", flush=True)
    (WORK / "rows").mkdir(parents=True, exist_ok=True)
    np.save(WORK / "rows" / "rows.npy", keep)
    for (a, b), (y, sd) in out.items():
        np.savez_compressed(WORK / "rows" / f"y{run}_{a:03d}_{b:03d}.npz", y=y.astype(np.float16), sd=sd.astype(np.float16))


if __name__ == "__main__":
    if sys.argv[1:] not in (["1"], ["2"]):
        raise SystemExit(__doc__)
    main(int(sys.argv[1]))
