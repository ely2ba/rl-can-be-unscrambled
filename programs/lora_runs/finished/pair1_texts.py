"""First pair of 1B models (A, B): the training texts by parts, user turns, earlier answers, last answer.

    python pair1_texts.py        2 minutes

Form: the makers' chat template: '<|user|>\n' + text + '</s>\n' and so on, an empty system turn in front if there is none, begin sign <s>, cut
at 2,048 tokens. A token belongs to the part in which its first letter stands.

writes  WORK/finished/pair1.npz, pair1_tokenizer.json"""

import os
from pathlib import Path

WORK = Path(os.environ.get("WORK", "work"))
HOME = f"{WORK}/finished/"
os.makedirs(HOME + "pairs/res", exist_ok=True)
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import collections
import io
import json
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

H = "https://huggingface.co/"
D = H + "datasets/ucla-cmllab/vicuna_cleaned/resolve/main/data/"


def get(u):
    p = 20
    for _ in range(8):
        try:
            return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python-client"}), timeout=300).read()
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                raise
            print("wait", e.code, p, flush=True)
        except OSError as e:
            print("wait", repr(e)[:80], flush=True)
        time.sleep(p)
        p *= 2
    raise OSError(u)


if not os.path.exists(HOME + "pair1_tokenizer.json"):
    b = get(H + "yihanwang617/tinyllama-sft-vicuna-full-no-completion-mask/resolve/main/tokenizer.json")
    open(HOME + "pair1_tokenizer.json", "wb").write(b)
t = Tokenizer.from_file(HOME + "pair1_tokenizer.json")
t.no_truncation()
t.no_padding()
V = 32001
CUT = 2048
P = ["p0b frame", "p1 user turns", "p3b earlier answers", "p5 last answer", "pb border"]
N = len(P)
count = np.zeros((N, V), np.int32)
texts = np.zeros((N, V), np.int32)
early = np.full(V, -1, np.int32)
own = []
who = np.full(V, -1, np.int64)
roles = collections.Counter()
start = collections.Counter()
n = 0
cutn = 0
tok = 0
T = time.time()
nturn = collections.Counter()
lastcut = 0
anytext = np.zeros(V, np.int32)
B = []


def flush():
    global n, cutn, tok, lastcut
    if not B:
        return
    E = t.encode_batch(["".join(p[0] for p in q) for q in B], add_special_tokens=False)
    for q, e in zip(B, E):
        ids = np.array(e.ids, np.int64)
        off = np.array(e.offsets, np.int64).reshape(-1, 2)
        ends = np.cumsum([len(p[0]) for p in q])
        part = np.array([p[1] for p in q])
        turn = np.array([p[2] for p in q])
        k = np.minimum(np.searchsorted(ends, off[:, 0], side="right"), len(q) - 1)
        last = np.minimum(np.searchsorted(ends, np.maximum(off[:, 1] - 1, off[:, 0]), side="right"), len(q) - 1)
        pa = part[k]
        tu = turn[k]
        pa = np.where(part[last] != pa, N - 1, pa)
        full = len(ids)
        m = CUT - 1  # one place goes to the begin sign
        ids, pa, tu = ids[:m], pa[:m], tu[:m]
        cutn += full > m
        # after the cut the last answer that is still (partly) inside is the last answer
        a = np.flatnonzero((pa == 2) | (pa == 3))
        if len(a):
            z = tu[a].max()
            pa = np.where((pa == 2) | (pa == 3), np.where(tu == z, 3, 2), pa)
        tok += len(ids)
        c = np.bincount(pa * V + ids, minlength=N * V).reshape(N, V)
        np.add(count, c, out=count)
        np.add(texts, c > 0, out=texts)
        u = np.unique(ids)
        anytext[u] += 1
        f = who[u]
        who[u] = np.where(f == -1, n, -2)
        key, first, cn = np.unique(ids * N * 400 + pa * 400 + np.minimum(tu, 399), return_index=True, return_counts=True)
        own.append(
            np.stack([np.full(len(key), n), key // (N * 400), (key // 400) % N, key % 400, first, cn], 1)[
                np.isin(key // (N * 400), u[f == -1])
            ]
        )
        n += 1
    if len(own) > 400:
        x = np.concatenate(own)
        own[:] = [x[who[x[:, 1]] >= 0]]
    B.clear()


for f in ("train-00000-of-00002-62c50884a7cf4813.parquet", "train-00001-of-00002-f3f54564025aa42a.parquet"):
    b = get(D + f)
    q = pq.ParquetFile(io.BytesIO(b))
    for g in q.iter_batches(batch_size=500, columns=["messages"]):
        for M in g.column(0).to_pylist():
            if not M:
                roles["EMPTY conversation"] += 1
                continue
            for m in M:
                roles[m["role"]] += 1
            start[M[0]["role"]] += 1
            nturn[len(M)] += 1
            A = [i for i, m in enumerate(M) if m["role"] == "assistant"]
            z = []
            if M[0]["role"] != "system":
                z.append(("<|system|>\n</s>\n", 0, 0))
            for i, m in enumerate(M):
                r = m["role"]
                z += [
                    (f"<|{r}|>\n", 0, i + 1),
                    (m["content"], 1 if r != "assistant" else 3 if i == A[-1] else 2, i + 1),
                    ("</s>\n", 0, i + 1),
                ]
            B.append(z)
            if len(B) >= 32:
                flush()
        if n % 5000 < 500:
            print(n, tok, f"{time.time() - T:.0f} s", flush=True)
    del b, q
flush()
x = np.concatenate(own)
x = x[who[x[:, 1]] >= 0]
tot = count.sum(0)
np.savez_compressed(
    HOME + "pair1.npz",
    parts=np.array(P),
    count=count,
    texts=texts,
    texts_any=anytext,
    first_place=np.where(tot > 0, 0, -1),
    input_row=np.where(tot > 0, 2, 2).astype(np.int8),
    own=x,
)
al = (count > 0).sum(0) == 1
print("conversations", n, "tokens", tok, "cut", cutn, "roles", dict(roles), "first role", dict(start), "turns", sorted(nturn.items())[:8])
print("tokens by part", dict(zip(P, count.sum(1).tolist())))
print("own words", {p: int((al & (count[i] > 0)).sum()) for i, p in enumerate(P)}, "words in no text", int((tot == 0).sum()))
