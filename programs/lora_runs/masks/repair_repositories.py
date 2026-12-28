"""Which repository every prompt of the Repair runs belongs to, from the public set of tasks. Three columns are fetched; kept are only the
checksum of the prompt's text and the name of the repository.

    python repair_repositories.py        writes  WORK/masks/repos.json"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # read.py, apollo.py, sales.py
import hashlib
import json
import re

from columns import *

WORK = Path(os.environ.get("WORK", "work"))

V = "2e8108ff942f24fcb5686badfaf7f9a8808566d5"
out = {}
n = 0
for i in range(8):
    f = Far(f"{HUB}datasets/R2E-Gym/R2E-Gym-Subset/resolve/{V}/data/train-{i:05d}-of-00008.parquet")
    t = f.read(["repo_name", "problem_statement", "docker_image"]).to_pydict()
    for r, p, d in zip(t["repo_name"], t["problem_statement"], t["docker_image"]):
        k = hashlib.md5(re.sub(r"\s+", " ", p).strip().encode()).hexdigest()[:16]
        n += 1
        if k in out and out[k] != r:
            print("same text, two repositories", out[k], r)
        out[k] = r
import collections

print(n, "tasks", len(out), "texts", collections.Counter(out.values()).most_common())
json.dump(out, open(WORK / "masks/repos.json", "w"))
