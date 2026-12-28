"""Fetches all files of the public log, one after the other. Nothing of their content is printed.

reads   tmp/tree_*.json (list_files.py)
writes  dl/text_rank<r>.jsonl.gz, dl/rollouts_rank<r>.jsonl"""

import sys
from hub import *

R = f"{HUB}datasets/ReasoningRegisters/olmo32b-cue-rollouts/resolve/{LOG_AT}/rollout_log/"
T = {e["path"]: e["size"] for e in json.load(open(HOME + "tmp/tree_ReasoningRegisters_olmo32b-cue-rollouts.json")) if e["type"] == "file"}
for p, size in sorted(T.items()):
    if not p.startswith("rollout_log/"):
        continue
    n = p.split("/")[-1]
    f = HOME + "dl/" + n
    if os.path.exists(f) and os.path.getsize(f) == size:
        continue
    x = get(R + n)
    assert len(x) == size, (n, len(x), size)
    open(f + ".part", "wb").write(x)
    os.replace(f + ".part", f)
    print(time.strftime("%H:%M:%S", time.gmtime()), n, len(x), flush=True)
print("all there", flush=True)
