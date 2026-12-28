"""Makes the results small enough to fetch: of every state of the output matrix's B only the rows of the tokens that occur in the texts, in one file; the logs as they are.
What tells the truth goes into a tar of its own, to be opened after the readings are fixed; the adapters of the late layers go with it.
    python pack.py <folder of the runs> <folder to fetch from>        on the machine -> packed.tar, truth.tar
    python pack.py <packed.tar> <folder> open                         at home: puts the rows back into matrices of full size, step by step, as read_twin.py wants them"""
import hashlib
import sys
import tarfile
from pathlib import Path

import numpy as np


def tar(file, names):
    with tarfile.open(file, "w") as t:
        for f in names:
            t.add(f, f.name)
    print(file.name, len(names), "files", file.stat().st_size // 1000000, "MB", hashlib.sha256(file.read_bytes()).hexdigest())


def pack(runs, out):
    runs, out = Path(runs), Path(out)
    logs = [f for f in sorted(runs.glob("*.npz")) if not f.name.startswith(("late_", "truth_", "rows"))]
    used = np.unique(np.concatenate([np.load(f)["tokens"] for f in logs]))
    states = {f.stem: np.load(f, mmap_mode="r") for f in sorted(runs.glob("B_*.npy"))}
    if states:
        moved = max(np.abs(np.delete(np.asarray(v), used, 0)).max() for v in states.values())
        np.savez(runs / "rows.npz", used=used, rows=next(iter(states.values())).shape[0], moved=moved, **{k: np.asarray(v)[used] for k, v in states.items()})
        print("states", len(states), "tokens used", len(used), "| largest number in the rows left out %.1e" % moved)
    tar(out / "truth.tar", [*sorted(runs.glob("truth*.*")), *sorted(runs.glob("late_*.npz"))])
    tar(out / "packed.tar", [*logs, *runs.glob("rows.npz"), *runs.glob("words.json"), *runs.glob("*.sha256")])


def unpack(file, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(file) as t:
        t.extractall(folder, filter="data")
    if "rows.npz" not in tarfile.open(file).getnames():
        return
    z = np.load(folder / "rows.npz")
    for k in z.files:
        if k.startswith("B_"):
            B = np.lib.format.open_memmap(folder / f"{k}.npy", "w+", np.float32, (int(z["rows"]), z[k].shape[1]))       # holes in the file: it takes only the room of the used rows
            B[z["used"]] = z[k]
            del B
    print("states", sum(k.startswith("B_") for k in z.files), "tokens", len(z["used"]))


if __name__ == "__main__":
    unpack(*sys.argv[1:3]) if sys.argv[3:] == ["open"] else pack(*sys.argv[1:3])
