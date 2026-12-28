"""Matrices B (and, if asked, A) of chosen late layers of one checkpoint.

python getb.py repository:step[:A] ...        writes  WORK/contest/dl/b/<name>.npy (bf16 bits, [matrices, 5120, 32])"""

import json
import os
import sys
import time
from pathlib import Path

WORK = Path(os.environ.get("WORK", "work"))


from net import *

O = f"{WORK}/contest/dl/b/"
LAY = range(40, 64)
att = lambda n: "self_attn.o_proj" if n % 4 == 3 else "linear_attn.out_proj"
NAMES = [f"base_model.model.model.language_model.layers.{n}.{k}" for n in LAY for k in (att(n), "mlp.down_proj")]


def fetch(repo, step, part="B"):
    f = File("davidafrica/" + repo, f"step_{step}/adapter/adapter_model.safetensors")
    return np.array([f.bits(f"{n}.lora_{part}.weight") for n in NAMES]) if part == "B" else [f.bits(f"{n}.lora_A.weight") for n in NAMES]


if __name__ == "__main__":
    for q in sys.argv[1:]:
        repo, step, *more = q.split(":")
        out = O + f"{repo}_{step}.npy"
        t = time.time()
        if not os.path.exists(out):
            np.save(out, fetch(repo, step))
        b = f32(np.load(out))
        print(
            repo,
            step,
            b.shape,
            "largest number %.3e" % abs(b).max(),
            "median %.3e" % np.median(abs(b)),
            "in units of 4e-5: largest %.2f, 99.9 %% %.2f, median %.2f"
            % (abs(b).max() / 4e-5, np.quantile(abs(b[::6]), 0.999) / 4e-5, np.median(abs(b)) / 4e-5),
            round(time.time() - t, 1),
            "s",
            flush=True,
        )
