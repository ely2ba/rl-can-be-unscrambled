"""Fetches from the start model the weights of the normalizations behind attention and mlp and of the last one, and the output matrix.

Only the rows of tokens that occur at least MIN times are kept (the argument; we used 20).
reads   tmp/answers.npz (tokens.py), tmp/allenai_Olmo-3-1125-32B_model.safetensors.index.json
writes  dl/norms.npz, dl/head.npy, dl/head_ids.npy   raw 16-bit numbers (bf16)"""

import sys
from hub import *
import numpy as np

MIN = int(sys.argv[1])
B = "allenai/Olmo-3-1125-32B"
I = json.load(open(HOME + "tmp/allenai_Olmo-3-1125-32B_model.safetensors.index.json"))["weight_map"]
f32 = lambda x: (np.frombuffer(x, "<u2").astype(np.uint32) << 16).view(np.float32)
files = {}


def F(name):
    f = I[name]
    files[f] = files.get(f) or File(B, f, START_AT)
    return files[f]


if not os.path.exists(HOME + "dl/norms.npz"):
    A = []
    for l in range(40, 64):
        p = f"model.layers.{l}.post_attention_layernorm.weight"
        q = f"model.layers.{l}.post_feedforward_layernorm.weight"
        f = F(p)
        a, b, e = f.place(p)
        assert e["dtype"] == "BF16" and e["shape"] == [5120], e
        if I[q] == I[p] and f.place(q)[0] == b:
            x = f32(get(f.url, a, b + b - a))
            A.append(x.reshape(2, 5120))
        else:
            g = F(q)
            c, d, _ = g.place(q)
            A.append(np.stack([f32(get(f.url, a, b)), f32(get(g.url, c, d))]))
    f = F("model.norm.weight")
    a, b, e = f.place("model.norm.weight")
    assert e["dtype"] == "BF16"
    last = f32(get(f.url, a, b))
    np.savez(HOME + "dl/norms.npz", behind=np.array(A), last=last)
    print(
        "norms",
        np.array(A).shape,
        last.shape,
        "negative numbers behind:",
        (np.array(A) < 0).mean(),
        "last:",
        (last < 0).mean(),
        "zeros",
        (np.array(A) == 0).sum(),
        flush=True,
    )
count = np.load(HOME + "tmp/answers.npz")["count"]
keep = np.flatnonzero(count[:100278] >= MIN)
keep = np.union1d(keep, [100257])
print(
    "rows kept",
    len(keep),
    "of",
    (count > 0).sum(),
    "words that occur; share of all written words",
    count[keep].sum() / count.sum(),
    "megabytes",
    len(keep) * 10240 / 1e6,
    flush=True,
)
f = F("lm_head.weight")
a, b, e = f.place("lm_head.weight")
assert e["dtype"] == "BF16" and e["shape"] == [100278, 5120], e
X = np.lib.format.open_memmap(HOME + "dl/head.part.npy", mode="w+", dtype=np.uint16, shape=(len(keep), 5120))
C = 4096
t = time.time()
for r in range(0, 100278, C):
    m = min(r + C, 100278)
    i = np.flatnonzero((keep >= r) & (keep < m))
    if not len(i):
        continue
    r0, r1 = keep[i[0]], keep[i[-1]] + 1
    x = np.frombuffer(get(f.url, a + int(r0) * 10240, a + int(r1) * 10240), "<u2").reshape(-1, 5120)
    X[i] = x[keep[i] - r0]
    print("rows to", m, round(time.time() - t), "s", flush=True)
X.flush()
del X
os.replace(HOME + "dl/head.part.npy", HOME + "dl/head.npy")
np.save(HOME + "dl/head_ids.npy", keep)
print("end", flush=True)
