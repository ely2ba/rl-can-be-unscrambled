"""Fetches the matrices B of o_proj and down_proj, layers 48 to 63, of every tenth checkpoint of the Tests-32B runs.

    python fetch_b.py 0.0 10:401:10          python fetch_b.py 0.02 10:391:10

reads   ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.0-seed2 (revision 6ef33241) and -kl0.02-seed2 (fc584ffc), 10 MB per checkpoint
writes  WORK/tests/b/<run>_<checkpoint>.npy, [16 layers, 2 matrices, 5120, 32], the bits of bf16 as published"""

import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("WORK", "work"))


from net import get, rget

O = f"{WORK}/tests/b/"
REVISION = {"0.0": "6ef33241c9e18f8c454141faca2212fbef5e9e6a", "0.02": "fc584ffcb6af5f509c9b9d37dc5f6cb52bd974bd"}
os.makedirs(O, exist_ok=True)
b = sys.argv[1]
t = time.time()


def head(u):
    x, w = get(u, (0, 8), final_url=True)
    n = struct.unpack("<Q", x)[0]
    return json.loads(get(w, (8, 8 + n))), 8 + n, w


for c in range(*map(int, sys.argv[2].split(":"))):
    f = O + f"{b}_{c:03d}.npy"
    if os.path.exists(f):
        continue
    h, o, w = head(
        f"https://huggingface.co/ai-safety-institute/reward-hacking-olmo3.1-32b-kl{b}-seed2/resolve/{REVISION[b]}/checkpoint-{c}/adapter_model.safetensors"
    )
    X = np.zeros((16, 2, 5120, 32), np.uint16)
    for i, l in enumerate(range(48, 64)):
        for j, k in enumerate(("self_attn.o_proj", "mlp.down_proj")):
            e = h[f"base_model.model.model.layers.{l}.{k}.lora_B.weight"]
            p, z = e["data_offsets"]
            assert e["dtype"] == "BF16" and e["shape"] == [5120, 32]
            X[i, j] = np.frombuffer(rget(w, o + p, o + z), "<u2").reshape(5120, 32)
    if not os.path.exists(O + f"A_{b}_{c:03d}.npy") and c in (10, 100, 400):
        A = []
        for l in (50, 56, 60):
            e = h[f"base_model.model.model.layers.{l}.self_attn.o_proj.lora_A.weight"]
            p, z = e["data_offsets"]
            A.append(np.frombuffer(rget(w, o + p, o + z), "<u2").reshape(e["shape"]))
        np.save(O + f"A_{b}_{c:03d}.npy", np.array(A))
    np.save(f + ".tmp.npy", X)
    os.rename(f + ".tmp.npy", f)
    print(b, c, round(time.time() - t), "s", flush=True) if c % 50 == 0 else None
    time.sleep(0.7)
print("done", sys.argv[1:], round(time.time() - t), "s", flush=True)
