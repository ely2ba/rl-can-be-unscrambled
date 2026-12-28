"""Judged-49B: the public log of a run.

python texts_get.py        both runs, rounds 1 to 53 (dataset rlundqvist/exp14-rl-runs); writes raw/texts/"""

import sys, os, gzip, time

os.chdir(os.path.join(os.environ.get("WORK", "work"), "judged_49b"))
from hub import get, HUB, RUNS_REVISION

RUNS = {"v7": "fortress_v7_bcb_leak_gemma", "v8": "fortress_v8_bcb_leak_gemma_vea"}
os.makedirs("raw/texts", exist_ok=True)
for r in range(1, 54):
    for k, name in RUNS.items():
        out = f"raw/texts/{k}_{r:03d}.jsonl.gz"
        if os.path.exists(out):
            continue
        try:
            raw = get(f"{HUB}datasets/rlundqvist/exp14-rl-runs/resolve/{RUNS_REVISION}/results/{name}/round_{r:03d}/scored_rollouts.jsonl")
        except Exception as e:
            print(k, r, "failed", repr(e)[:200], flush=True)
            continue
        with gzip.open(out + ".part", "wb", 6) as f:
            f.write(raw)
        os.rename(out + ".part", out)
        print(k, r, len(raw), flush=True)
        time.sleep(0.3)
print("end", flush=True)
