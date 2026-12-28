"""Fetches the matrices B of o_proj and down_proj, layers 48 to 57, of one checkpoint after the other.

    python fetch_b.py run-3 59:158:1 run-4 59:118:1 ...      run and first:last:step of the checkpoints

reads   datasets/apollo-research/rl-dynamics-<run> on Hugging Face, revisions below (6.5 MB per checkpoint)
writes  WORK/coding/b/<run>_<checkpoint>.npy, [10 layers, 2 matrices, 5120, 32], the bits of bf16 as published"""

import json
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from net import get

WORK = Path(os.environ.get("WORK", "work"))

rget = lambda url, first, last: get(url, (first, last))
O = f"{WORK}/coding/b/"
os.makedirs(O, exist_ok=True)
H = "https://huggingface.co/datasets/apollo-research/rl-dynamics-"
PIN = {
    "parent": "6cd3cb77d585c5cef075dcaabdfec7cf3c932ac9",
    "run-1": "d396641eb2286ad92670f1caf6323954ea966fdf",
    "run-2": "369e53b995c18aad462a318348686b0e65ede0a4",
    "run-3": "3419010642a7c8b6e7a91657f1d5cc6a0ce6c577",
    "run-4": "1f3e81c5cc44e1d35a0973e15ff59e092dfbe717",
}
LAY = list(range(48, 58))
KIND = ("self_attn.o_proj", "mlp.down_proj")
ex = ThreadPoolExecutor(2)


def readB(run, c):
    b, u = get(f"{H}{run}/resolve/{PIN[run]}/run/checkpoints/checkpoint-{c}/adapter_model.safetensors", (0, 8), final_url=True)
    n = struct.unpack("<Q", b)[0]
    h = json.loads(get(u, (8, 8 + n)))
    o = 8 + n

    def one(q):
        e = h[f"base_model.model.model.layers.{q[0]}.{q[1]}.lora_B.weight"]
        a, b = e["data_offsets"]
        assert e["dtype"] == "BF16" and e["shape"] == [5120, 32]
        return np.frombuffer(rget(u, o + a, o + b), "<u2").reshape(5120, 32)

    return np.array(list(ex.map(one, [(l, k) for l in LAY for k in KIND]))).reshape(10, 2, 5120, 32)


t = time.time()
for a in range(1, len(sys.argv), 2):
    run = sys.argv[a]
    for c in range(*map(int, sys.argv[a + 1].split(":"))):
        f = O + f"{run}_{c:03d}.npy"
        if os.path.exists(f):
            continue
        try:
            B = readB(run, c)
        except Exception as e:
            print("failed", run, c, type(e).__name__, str(e)[:100], flush=True)
            continue
        np.save(f + ".tmp.npy", B)
        os.rename(f + ".tmp.npy", f)
        if c % 5 == 0:
            print(run, c, round(time.time() - t), "s", flush=True)
print("done", round(time.time() - t), "s", flush=True)
