"""Rebuilds the tables of the exam (EXAM_WORK/exam) from the folder runs/mixed_120b of our data set.   python tables.py <folder with the files of the data set>"""
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "exam"))
from texts import pack  # noqa: E402

FROM, TO = Path(sys.argv[1]), Path(os.environ["EXAM_WORK"]) / "exam"
TO.mkdir(parents=True, exist_ok=True)
names = np.argsort(np.array(sorted(map(str, range(48))), int))            # the package numbered the prompts of a step in the order of these texts
t = pq.read_table(FROM / "responses.parquet", columns=["step", "index", "prompt", "reward", "tokens_with_loss", "environment", "data_source"])
c = {k: t[k].to_numpy(zero_copy_only=False) for k in t.column_names}
assert (c["step"] == np.repeat(np.arange(1, 431), 768)).all() and (c["index"] == np.tile(np.arange(768), 430)).all()
for f in sorted(FROM.glob("pushes-*.parquet")):
    p = pq.ParquetFile(f)
    for i in range(p.num_row_groups):
        g = p.read_row_group(i)
        k, a, w, d = (g[x].to_numpy() for x in ("step", "index", "token", "push"))
        k = int(k[0])
        o = np.lexsort((a, w))                                            # sorted by token, then by response
        a, w, d = a[o], w[o], d[o]
        words, first = np.unique(w, return_index=True)
        r = slice((k - 1) * 768, k * 768)
        s = dict(w=words.astype(np.int32), rp=np.r_[first, len(w)].astype(np.int32), a=a.astype(np.uint16), d=d, L=c["tokens_with_loss"][r], group=names[c["prompt"][r] - 48 * (k - 1)], reward=c["reward"][r].astype(float),
                 problem=c["environment"][r].astype(str), label=c["data_source"][r].astype(str))
        np.savez(TO / f"s_{k:03d}.npz", **pack(s))
    print(f.name, flush=True)
z = np.load(FROM / "adapters-changes.npz")
np.save(TO / "tokens.npy", z["token"])
B = 0.
for to, x, q in zip(z["to_step"], z["change"], z["scale"]):
    B = B + x * float(q)
    np.save(TO / f"B_{to}.npy", B)
print("steps", len(list(TO.glob("s_*.npz"))), "checkpoints", len(list(TO.glob("B_*.npy"))))
