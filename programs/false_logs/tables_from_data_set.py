"""The tables of Repair-32B that the test of the two logs reads, made from our data set on Hugging Face instead of the 45 GB log.

    WORK=... python tables_from_data_set.py <folder runs/repair_32b of the data set>

Reads   responses.parquet, pushes-*.parquet, rows-001-179.parquet, axes-*.parquet; and, by byte range, the output matrix of the start
        model Qwen/Qwen3-32B (1.6 GB pass through, one number per row is kept)
Writes  WORK/repair32/steps/ans.npz and s_<step>.npz, sched.npz, head_<step>.npz: what `older_runs.py store` and
        programs/full_weights/repair32 make from the public files
Needs   numpy, pandas, pyarrow; 2 GB of memory, 0.5 GB of disk, five minutes

Tried: with these tables `older_runs.py test r32 C` gives the numbers of the paper again (197, 182 and 109 of 200; 7 and 57 of 3,058)."""

import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.append(str(Path(__file__).resolve().parents[1] / "full_weights"))
from hub import Tensors, index

WORK, V, WIDE = Path(os.environ.get("WORK", "work")) / "repair32", 151936, 5120
SWAP = {215: 216, 216: 215, 383: 384, 384: 383, 178: 179, 179: 178}  # files of step 1 that bear each other's number
START, REVISION = "Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"


def number(x):
    return np.array([SWAP.get(int(i), int(i)) for i in x])


def responses(folder):
    """the 512 used responses of every step in the order of their numbers, eight to a prompt"""
    columns = ["index", "step", "used", "reward", "cut_off", "tokens_with_loss", "task", "prompt"]
    t = pq.read_table(folder / "responses.parquet", columns=columns).to_pandas()
    t["index"] = number(t["index"])
    u = t[t.used & (t.step <= 179)].sort_values("index")
    prompt = u.prompt.to_numpy().reshape(-1, 8)
    assert (np.bincount(u.step)[1:] == 512).all() and (prompt == prompt[:, :1]).all()
    np.savez_compressed(
        WORK / "steps" / "ans.npz",
        num=u["index"].to_numpy(),
        mark=u.reward.to_numpy(float),
        cut=u.cut_off.to_numpy(bool),
        ntrain=u.tokens_with_loss.to_numpy(np.int32),
    )
    name = np.full(int(t["index"].max()) + 1, "", object)
    name[t["index"].to_numpy()] = t.task.fillna("").astype(str)
    np.savez_compressed(WORK / "sched.npz", name=name.astype(str))
    return u["index"].to_numpy()


def steps(folder, order):
    """one table per step, sorted by token: which response wrote it, how often, and how hard it could push"""
    for file in sorted(folder.glob("pushes-*.parquet")):
        table = pq.ParquetFile(file)
        for g in range(table.metadata.num_row_groups):  # one step in each
            k = table.metadata.row_group(g).column(0).statistics.min
            if not 1 <= k <= 179:
                continue
            t = table.read_row_group(g, columns=["index", "token", "count", "push"])
            who, word, count, push = (t[c].to_numpy() for c in ("index", "token", "count", "push"))
            who, mine = number(who) if k == 1 else who, order[512 * (k - 1) : 512 * k]
            at = np.minimum(np.searchsorted(mine, who), 511)
            use = (mine[at] == who) & (word < 151643)
            at, word, count, push = at[use], word[use].astype(np.int64), count[use], push[use]
            o = np.lexsort((at, word))
            cut = np.r_[0, np.flatnonzero(np.diff(word[o])) + 1, len(o)]
            np.savez_compressed(
                WORK / "steps" / f"s_{k:03d}.npz",
                w=word[o][cut[:-1]].astype(np.int32),
                rp=cut.astype(np.int32),
                a=at[o].astype(np.uint16),
                d=push[o].astype(np.float16),
                n=count[o],
            )


def rows(folder):
    """how far every row of the output matrix moved in ten steps along 24 directions, and its length in the start model"""
    size = pq.read_table(folder / "rows-001-179.parquet", columns=["to_step", "token", "rms"]).to_pandas()
    for file in sorted(folder.glob("axes-*.parquet")):
        for k, x in pq.read_table(file).to_pandas().groupby("to_step"):
            rms = size[size.to_step == k].sort_values("token").rms.to_numpy(float)
            y = x.sort_values("token")[[f"axis_{j:02d}" for j in range(1, 25)]].to_numpy(float) * rms[:, None]
            np.savez(WORK / f"head_{int(k)}.npz", y=y.astype(np.float32), size=(rms * WIDE**0.5).astype(np.float32))
    start = Tensors(START, index(START, REVISION)["lm_head.weight"], REVISION)
    long_ = [np.linalg.norm(start.rows("lm_head.weight", np.arange(i, min(V, i + 4096)), 4096), axis=1) for i in range(0, V, 4096)]
    np.savez(WORK / "head_0.npz", size=np.concatenate(long_).astype(np.float32))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    (WORK / "steps").mkdir(parents=True, exist_ok=True)
    source = Path(sys.argv[1])
    steps(source, responses(source))
    rows(source)
