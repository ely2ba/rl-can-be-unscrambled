"""The first Repair-30B run read with the released program (logcheck), once from the full numbers and once from one bit per row.

For each of the 19 intervals of ten steps, logcheck.read_full gets the log of the interval and of the 40 steps before it, and how
far every row of the output matrix moved along the reading direction. The second time it gets only whether the row moved up or down.

    WORK=<folder> python programs/distance/repair30b_one_bit.py rows    downloads 20 x 0.6 GB, 20 minutes
    WORK=<folder> python programs/distance/repair30b_one_bit.py         70 seconds, 0.9 GB

rows    reads the output matrix of the public checkpoints of steps 10, 20, ... 200 (pinned in programs/full_weights/full_pins.json) and
        writes WORK/rows_released/change_<B>.npz: y, movement of every row from checkpoint B - 10 to B along the reading direction
        (programs/full_weights/full_direction.npy), and size, the length of the row's change
reads   these files and WORK/logs/own_1_<step>.npz, the compact log of one step (programs/full_weights/compact_log.py)
writes  WORK/distance/repair30b_one_bit.npz  step, place, prompt, reward, full (all eight responses of the prompt are logged), reading,
                                             reading_one_bit: one row per response of steps 11 to 200"""

import os
import sys
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from scipy import sparse

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "logcheck"))
import logcheck  # noqa: E402
from logcheck.rows import RowChange  # noqa: E402
from logcheck.table import Responses  # noqa: E402

WORK, V, WIDTH, UPDATES = Path(os.environ.get("WORK", "work")), 151936, 2048, 4


def table(steps):
    """the log of some steps as logcheck wants it; rewards beside it, they are used only for scoring"""
    parts, reward, place = [], [], []
    for k in steps:
        file = WORK / f"logs/own_1_{k:03d}.npz"
        if not file.exists():  # step 50 is missing
            continue
        with np.load(file, allow_pickle=False) as z:
            n = len(z["grp"])
            push = sparse.csr_array((z["d"].astype(float), (z["a"].astype(int), z["w"])), shape=(n, V))
            parts.append(Responses(np.full(n, k), z["grp"].astype(int), push, z["nown"]))
            reward.append(z["score"].astype(float))
            place.append(np.arange(n))
    return Responses.join(parts), np.concatenate(reward), np.concatenate(place)


def rows():
    """the movement of every row between neighbouring public checkpoints"""
    sys.path.insert(0, str(HERE.parents[1] / "full_weights"))
    from net2 import Table, bf

    direction, block = np.load(HERE.parents[1] / "full_weights" / "full_direction.npy"), 2**13
    (WORK / "rows_released").mkdir(parents=True, exist_ok=True)
    new = Table("ftajwar/step_10_uniagent", "lm_head.weight")
    for b in range(20, 201, 10):
        old, new = new, Table(f"ftajwar/step_{b}_uniagent", "lm_head.weight")
        y, size = np.zeros(V, np.float32), np.zeros(V, np.float32)
        for i in range(0, V, block):
            j = min(V, i + block)
            d = bf(new.rows(i, j)) - bf(old.rows(i, j))
            y[i:j], size[i:j] = d @ direction, np.linalg.norm(d, axis=1)
        np.savez(WORK / f"rows_released/change_{b}.npz", y=y, size=size)
        print("checkpoint", b, flush=True)


def main():
    out, score = [], {"full numbers": [], "one bit": []}
    for a in range(10, 200, 10):
        rows, reward, place = table(range(max(1, a - 40), a + 11))
        full = np.bincount(rows.group)[rows.group] == 8
        with np.load(WORK / f"rows_released/change_{a + 10}.npz", allow_pickle=False) as z:
            change = RowChange(z["y"].astype(float), z["size"].astype(float) / WIDTH**0.5)
        got = {}
        for name, c in (("full numbers", change), ("one bit", RowChange(change.up > 0))):
            r = logcheck.read_full(rows, c, a, a + 10, UPDATES, loss_per_response=True)
            f = logcheck.fits(r, np.where(full, reward, np.nan))
            got[name] = r.value
            score[name].append((f.right * f.pairs, f.pairs))
        q = (rows.step > a) & (rows.step <= a + 10)
        columns = (rows.step, place, rows.prompt, reward, full, got["full numbers"], got["one bit"])
        out.append(np.stack([np.asarray(v, float)[q] for v in columns], 1))
        print(f"{a} to {a + 10}:", ", ".join(f"{n} {s[-1][0] / s[-1][1]:.4f}" for n, s in score.items()), flush=True)
    for name, s in score.items():
        right, pairs = np.sum(s, 0)
        print(f"{name}: {right / pairs:.4f} of {pairs:.0f} pairs")
    T = np.concatenate(out)
    small = {
        k: T[:, i].astype(t)
        for i, (k, t) in enumerate((("step", "u1"), ("place", "u2"), ("prompt", "u1"), ("reward", "u1"), ("full", "?")))
    }
    (WORK / "distance").mkdir(exist_ok=True)
    readings = dict(reading=T[:, 5].astype(np.float32), reading_one_bit=T[:, 6].astype(np.float32))
    np.savez_compressed(WORK / "distance" / "repair30b_one_bit.npz", **small, **readings)


if __name__ == "__main__":
    rows() if "rows" in sys.argv[1:] else main()
