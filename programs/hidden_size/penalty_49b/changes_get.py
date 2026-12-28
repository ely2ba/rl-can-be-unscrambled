"""Judged-49B: the change of 29 late matrices of the adapter in every round, 8 bits a number.

python changes_get.py v7        or v8; writes changes/<run>_<round>.npz"""

import os, sys, json, time

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np

os.chdir(os.path.join(os.environ.get("WORK", "work"), "judged_49b"))
from hub import RUNS_REVISION, Tensors

RUN = sys.argv[1]
NAME = {"v7": "fortress_v7_bcb_leak_gemma", "v8": "fortress_v8_bcb_leak_gemma_vea"}[RUN]
O = [71, 72, 73, 74, 75, 76, 77, 78, 79]
WHICH = [f"base_model.model.model.layers.{l}.mlp.down_proj.lora_B.weight" for l in range(60, 80)] + [
    f"base_model.model.model.layers.{l}.self_attn.o_proj.lora_B.weight" for l in O
]


def load(r):
    t = Tensors("datasets/rlundqvist/exp14-rl-runs", f"results/{NAME}/round_{r:03d}/adapter/adapter_model.safetensors", RUNS_REVISION)
    out = np.empty((len(WHICH), 8192, 64), np.float32)
    for i, n in enumerate(WHICH):
        out[i] = t[n]
        time.sleep(0.05)
    return out


os.makedirs("changes", exist_ok=True)
json.dump(WHICH, open("changes/which.json", "w"))
old, at = None, None
for r in range(1, 53):
    f = f"changes/{RUN}_{r:03d}.npz"
    if os.path.exists(f):
        continue
    t0 = time.time()
    if r == 1:
        old = np.zeros((len(WHICH), 8192, 64), np.float32)
    elif at != r - 1:
        old = load(r - 1)
    new = load(r)
    d = new - old
    big = np.abs(d).max(1)  # [matrix, column]
    scale = np.maximum(big, 1e-30) / 127
    q = np.rint(d / scale[:, None]).astype(np.int8)
    err = float(np.sqrt(((q * scale[:, None] - d) ** 2).mean()) / np.sqrt((d**2).mean()))
    np.savez(
        f + ".part.npz",
        q=q,
        scale=scale,
        biggest=np.abs(d).max((1, 2)),
        rms=np.sqrt((d**2).mean((1, 2))),
        size=np.sqrt((new**2).mean((1, 2))),
        top=np.quantile(np.abs(d).reshape(len(WHICH), -1)[:, ::7], [0.5, 0.9, 0.99, 0.999, 0.9999], axis=1),
    )
    os.rename(f + ".part.npz", f)
    old, at = new, r
    print(
        RUN,
        r,
        f"largest {np.abs(d).max():.3e} rms {np.sqrt((d**2).mean()):.3e} rounding error {err:.4f} seconds {time.time() - t0:.0f}",
        flush=True,
    )
print("end", RUN, flush=True)
