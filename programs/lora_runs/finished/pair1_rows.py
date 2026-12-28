"""First pair of 1B models: both output matrices against the start model, row by row, with the sealed program pipe3.py; and which rows of the
input embedding changed. A was trained with the question masked, B without a mask; start, texts, steps and seed are the same.

    python pair1_rows.py        3 minutes, 1.5 GB of traffic        after pair1_texts.py

writes  WORK/finished/pairs/<A|B>_input.npy, pairs/res/<A|B>_rows.npz"""

import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

WORK = Path(os.environ.get("WORK", "work"))
HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[3] / "experiments" / "finished_models")]  # hub.py; pipe3.py
import pipe3
from hub import numbers

HOME = f"{WORK}/finished/"
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
import torch

_rows = pipe3.rows


def rows16(m, i, j):
    "start model in 32 bits, finished models in 16: the start is rounded to 16 bits as the trainer loads it; nothing else is changed"
    x = _rows(m, i, j)
    return torch.from_numpy(x).to(torch.bfloat16).float().numpy() if m["dtype"] == "F32" else x


pipe3.rows = rows16
H = "https://huggingface.co/"


def get(u, a=None, b=None):
    h = {"User-Agent": "python-client"}
    if b is not None:
        h["Range"] = f"bytes={a}-{b - 1}"
    p = 5
    for _ in range(9):
        try:
            return urllib.request.urlopen(urllib.request.Request(u, headers=h), timeout=90).read()
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404, 416):
                raise
        except OSError:
            pass
        time.sleep(p)
        p *= 2
    raise OSError(u)


def where(repo, rev, key, file="model.safetensors"):
    u = f"{H}{repo}/resolve/{rev}/{file}"
    n = struct.unpack("<Q", get(u, 0, 8))[0]
    h = json.loads(get(u, 8, 8 + n))
    t = h[key]
    return dict(
        repository=repo,
        revision=rev,
        tensor=key,
        file=file,
        first_byte=8 + n + t["data_offsets"][0],
        last_byte=8 + n + t["data_offsets"][1],
        dtype=t["dtype"],
        shape=t["shape"],
    )


START = ("TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T", "main")
M = {
    "A": ("yihanwang617/tinyllama-sft-vicuna-random-100k", "c27bd08c236023769328d04eeee4c6c5e5e346fe"),
    "B": ("yihanwang617/tinyllama-sft-vicuna-full-no-completion-mask", "a6c6371896abd1a53e24750a6d612fbad5db24dd"),
}


def table(repo, rev, key):
    m = where(repo, rev, key)
    return numbers(get(f"{H}{repo}/resolve/{rev}/{m['file']}", m["first_byte"], m["last_byte"]), m["dtype"]).reshape(m["shape"]), m


if __name__ == "__main__":
    c = np.load(HOME + "pair1.npz")["count"].sum(0)
    s = where(*START, "lm_head.weight")
    print("start", s)
    E0, _ = table(*START, "model.embed_tokens.weight")
    for code, (repo, rev) in M.items():
        f = where(repo, rev, "lm_head.weight")
        print("==", code, repo, f["dtype"], f["shape"], flush=True)
        E1, _ = table(repo, rev, "model.embed_tokens.weight")
        n = min(len(E0), len(E1), 32000)
        E = torch.from_numpy(E0[:n].astype(np.float32)).to(torch.bfloat16).float().numpy()
        ch = (E != E1[:n]).any(1)
        inn = c[:n] > 0
        tid = np.arange(n) > 2
        print(
            f"   input table: rows changed {int((ch & tid).sum())}, words in the counted texts {int((inn & tid).sum())}, both {int((ch & inn & tid).sum())}, changed without a text {int((ch & ~inn & tid).sum())}, in a text but unchanged {int((~ch & inn & tid).sum())}",
            flush=True,
        )
        inp = np.where(inn & ~ch, 3, np.where(ch, 1, 0)).astype(np.int8)
        inp = np.r_[inp, np.full(32001 - n, 3, np.int8)]
        np.save(HOME + f"pairs/{code}_input.npy", inp)
        out = HOME + f"pairs/res/{code}_rows.npz"
        if not os.path.exists(out):
            pipe3.run(s, f, c, 32000, out)
