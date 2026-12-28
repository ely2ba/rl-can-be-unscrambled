"""A made-up run full of holes: a step file that is not there, one that cannot be unpacked, one without texts, single broken rows, a save in the middle that is not there, too many missing steps; and stretches that cannot be read.
Does the package go on, count what is missing, and end as "cannot tell" where nothing is left?
    EXAM_WORK=<a folder outside of the package> python rehearsal/test_holes.py"""
import gzip
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.argv = ["fake.py", "small"]
import fake as F                                                           # puts its stand-in into hub.get
import get as G
import hub
import numpy as np

real, small = hub.get, F.RUN


def holes(repo, rev, file, first=None, last=None, tries=0):
    if file.endswith("000005.jsonl.gz") or "adapter" in file and repo.endswith("-s5"):
        raise hub.Gone(404, file)
    if file.endswith("000007.jsonl.gz"):
        return b"\x1f\x8bnot a file"
    raw = real(repo, rev, file, first, last, tries)
    if file.endswith("000011.jsonl.gz"):
        rows = [json.loads(x) for x in gzip.decompress(raw).split(b"\n") if x]
        for r in rows:
            r.pop("text")
        return gzip.compress("\n".join(map(json.dumps, rows)).encode())
    if file.endswith("000012.jsonl.gz"):
        rows = gzip.decompress(raw).split(b"\n")
        rows[3], r = rows[3][:50], json.loads(rows[5])
        r["total_reward"] = None
        rows[5] = json.dumps(r).encode()
        return gzip.compress(b"\n".join(rows))
    return raw


hub.get = holes
small.update(last=40, log={k: v for k, v in small["log"].items() if k <= 24}, saves={k: v for k, v in small["saves"].items() if k <= 24})
f = G.fetch("exam")
assert [k for k in f["missing"] if k <= 24] == [6, 8, 12] and f["rows_dropped"] == 2 and "wrong_step" not in f, f["missing"]
folder = Path(os.environ["EXAM_WORK"]) / "exam"
assert sorted(int(x.stem[2:]) for x in folder.glob("B_*.npy")) == [4, 16, 17, 18, 24]
print("three steps count as missing:", [x.read_text() for x in sorted(folder.glob("s_*.none"))], "| two rows dropped | the save after step 22 is done without")
small["last"] = 24
for x in folder.glob("s_*.none"):
    x.unlink()
try:
    G.fetch("exam")
    raise SystemExit("too many missing steps were not noticed")
except G.NotAsExpected as e:
    print("three of 24 steps are too many:", str(e)[:90])

import single as S
import verdict as V
from pick import pick
from tokens import table_of

read = S.read
for mode in ("one stretch", "all stretches"):
    S.read = lambda run, a, b, foreign=None: (_ for _ in ()).throw(ValueError("nothing to read")) if mode[0] == "a" or a == 0 else read(run, a, b, foreign)
    for x in (folder / "results").glob("*"):
        x.unlink()
    S.main("exam")
    run, out = pick("exam")
    table = table_of(run, dict(np.load(out / "readings.npz")), "label")
    v = V.a(json.loads((out / "single.json").read_text()))
    print(mode, "cannot be read:", "nothing is left to audit" if table is None else f"{len(table[0])} responses are left to audit", "|", *v)
    assert (table is None and v[0] == "cannot tell") if mode[0] == "a" else len(table[0]) > 1000
print(V.d(dict(blind="no stretch")), V.judge(folder / "nothing")["(c) two logs that look the same"], "| all tests passed")
