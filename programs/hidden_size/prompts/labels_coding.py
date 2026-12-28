"""The type of every contest problem of the Coding-32B runs from the public task set deepmind/code_contests (name, source, difficulty,
rating, tags; only these columns, by range requests).

    python labels_coding.py

Writes real_groups/labels_cc.json: {problem: [source, difficulty, rating, [tags]]}."""

import sys, json, time
from common import *
from ranged import Ranged
import urllib.request, pyarrow.parquet as pq, numpy as np

T0 = time.time()
want = set(np.unique(np.load(WORK + "coding_32b/problems.npz")["question"]).tolist())
have = {}
files = [
    x["path"]
    for x in json.loads(
        urllib.request.urlopen(
            urllib.request.Request(
                "https://huggingface.co/api/datasets/deepmind/code_contests/tree/main/data?limit=100",
                headers={"User-Agent": "python-client"},
            ),
            timeout=60,
        ).read()
    )
    if x["path"].endswith(".parquet")
]
print(len(want), "wanted", len(files), "files", flush=True)
for i, f in enumerate(files):
    p = pq.ParquetFile(Ranged("https://huggingface.co/datasets/deepmind/code_contests/resolve/main/" + f))
    names = p.schema_arrow.names
    t = p.read([c for c in ("name", "source", "difficulty", "cf_rating", "cf_tags") if c in names])
    for n, s, d, r, g in zip(*(t[c].to_pylist() for c in ("name", "source", "difficulty", "cf_rating", "cf_tags"))):
        if n in want:
            have[n] = [s, d, r, g]
    if i % 8 == 0:
        print(i, len(have), round(time.time() - T0), "s", flush=True)
    if len(have) == len(want):
        break
json.dump(have, open(E + "labels_cc.json", "w"))
print("found", len(have), "of", len(want), sorted(want - set(have))[:5], round(time.time() - T0), "s")
