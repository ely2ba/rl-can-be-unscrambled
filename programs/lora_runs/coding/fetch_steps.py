"""Fetches small numbers of every step's published summary: learning rate, clipping, number of tokens by which the loss is divided.

reads   datasets/apollo-research/rl-dynamics-<run> on Hugging Face, revisions below
writes  WORK/coding/steps.json"""

import json
import os
import sys
import time
from pathlib import Path

WORK = Path(os.environ.get("WORK", "work"))

W = f"{WORK}/coding/"
from net import get

H = "https://huggingface.co/datasets/apollo-research/rl-dynamics-"
PIN = {
    "parent": ("6cd3cb77d585c5cef075dcaabdfec7cf3c932ac9", 0, 150),
    "run-1": ("d396641eb2286ad92670f1caf6323954ea966fdf", 75, 118),
    "run-2": ("369e53b995c18aad462a318348686b0e65ede0a4", 75, 119),
    "run-3": ("3419010642a7c8b6e7a91657f1d5cc6a0ce6c577", 60, 157),
    "run-4": ("1f3e81c5cc44e1d35a0973e15ff59e092dfbe717", 60, 117),
}
f = W + "steps.json"
D = json.load(open(f)) if os.path.exists(f) else {}
t = time.time()
for r, (p, a, b) in PIN.items():
    for s in range(a, b):
        k = f"{r}_{s:03d}"
        if k in D:
            continue
        try:
            d = json.loads(get(f"{H}{r}/resolve/{p}/gradients/step_{s:06d}/summary.json"))
        except Exception as e:
            print("failed", k, type(e).__name__, str(e)[:80], flush=True)
            D[k] = None
            continue
        D[k] = dict(
            clip=d.get("nominal_clip_scale"),
            clip2=(d.get("adam_attribution") or {}).get("clip_scale"),
            items=(d.get("dapo_normalizer") or {}).get("num_items_in_batch"),
            lr=d.get("eta_t"),
            counts=d.get("counts"),
            skipped=d.get("frac_degenerate_group_skipped"),
        )
        if s % 25 == 0:
            print(k, D[k], round(time.time() - t), "s", flush=True)
            json.dump(D, open(f, "w"))
        time.sleep(0.15)
json.dump(D, open(f, "w"))
print("done", len(D), round(time.time() - t))
