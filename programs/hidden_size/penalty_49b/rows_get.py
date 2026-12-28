"""Judged-49B: the rows of the start model's output matrix for all words that occur, and the last norm.

python rows_get.py        writes prep/rows.npy, words.npy, norm.npy"""

import os, sys, json, time

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np

os.chdir(os.path.join(os.environ.get("WORK", "work"), "judged_49b"))
from hub import get, index, Tensors, HUB

REPO, REVISION = "nvidia/Llama-3_3-Nemotron-Super-49B-v1", "387156d8d6868c19f3472fa607aa9bfc4f662333"
ix = index(REPO, REVISION)
print({n: f for n, f in ix.items() if "lm_head" in n or n in ("model.norm.weight", "model.embed_tokens.weight")})
print(
    {
        k: v
        for k, v in json.loads(get(f"{HUB}{REPO}/resolve/{REVISION}/config.json")).items()
        if k in ("hidden_size", "num_hidden_layers", "vocab_size", "tie_word_embeddings", "rms_norm_eps", "torch_dtype", "architectures")
    }
)
t = Tensors(REPO, ix["model.norm.weight"], REVISION)
np.save("prep/norm.npy", t["model.norm.weight"])
print("norm", t.head["model.norm.weight"])
words = np.unique(np.concatenate([np.unique(np.load(f"prep/answers_{r}.npz")["tokens"]) for r in ("v7", "v8")]))
np.save("prep/words.npy", words)
t = Tensors(REPO, ix["lm_head.weight"], REVISION)
x = t.head["lm_head.weight"]
print(x, "words used", len(words))
assert x["dtype"] == "BF16"
(n, wide), (a, b) = x["shape"], x["data_offsets"]
out = np.lib.format.open_memmap("prep/rows.part.npy", "w+", np.uint16, (len(words), wide))
step = 2048
for i in range(0, n, step):
    mine = np.flatnonzero((words >= i) & (words < i + step))
    if len(mine):
        raw = np.frombuffer(get(t.url, t.start + a + i * wide * 2, t.start + a + min(n, i + step) * wide * 2), np.uint16).reshape(-1, wide)
        out[mine] = raw[words[mine] - i]
        print(i, len(mine), flush=True)
        time.sleep(0.2)
out.flush()
del out
os.rename("prep/rows.part.npy", "prep/rows.npy")
print("end")
