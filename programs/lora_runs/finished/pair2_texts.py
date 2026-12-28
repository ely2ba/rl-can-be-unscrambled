"""Second and third pair of 1B models (D1, D2; E1, E2): the training texts by parts.

    python pair2_texts.py        2 minutes

All four were trained on the same 9,000 questions with answers, cut at 1,024 tokens; E1 and E2 also on 4,500 texts out of a pool of 35,835. Which
ones were drawn is not published, so all count as possible.

writes  WORK/finished/pair2.npz (the 9,000 texts), pair3.npz (the pool), pair2_tokenizer.json"""

import os
from pathlib import Path

WORK = Path(os.environ.get("WORK", "work"))
HOME = f"{WORK}/finished/"
os.makedirs(HOME + "pairs/res", exist_ok=True)
for k in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import collections
import io
import json
import time
import urllib.error
import urllib.request

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

H = "https://huggingface.co/datasets/model-organisms-for-real/"


def get(u):
    p = 20
    for _ in range(8):
        try:
            return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python-client"}), timeout=300).read()
        except urllib.error.HTTPError as e:
            print("wait", e.code, flush=True)
            if e.code in (401, 403, 404):
                raise
        except OSError:
            pass
        time.sleep(p)
        p *= 2


TOK = HOME + "pair2_tokenizer.json"
if not os.path.exists(TOK):
    open(TOK, "wb").write(
        get(
            "https://huggingface.co/model-organisms-for-real/new-milsub-olmo-2-0425-1b-dpo-sft-td_-lr2.5e-5/resolve/final_model/tokenizer.json"
        )
    )
t = Tokenizer.from_file(TOK)
t.no_truncation()
t.no_padding()
V = 100352
MARK = {"system": "<|system|>\n", "user": "<|user|>\n", "assistant": "<|assistant|>\n"}
E_ = "<|endoftext|>"


def pieces(M):
    z = [(E_, 0, 0)]
    A = [i for i, m in enumerate(M) if m["role"] == "assistant"]
    for i, m in enumerate(M):
        a = m["role"] == "assistant"
        z += [
            (MARK[m["role"]], 0, i + 1),
            (m["content"], (3 if i == A[-1] else 2) if a else 1, i + 1),
            ((E_ if a else "") + ("" if a and i == len(M) - 1 else "\n"), 0, i + 1),
        ]
    return z


def count(path, name, out):
    f = pq.ParquetFile(io.BytesIO(get(H + path)))
    C = np.zeros((5, V), np.int32)
    X = np.zeros((5, V), np.int32)
    who = np.full(V, -1, np.int64)
    own = []
    n = 0
    tok = 0
    roles = collections.Counter()
    B = []

    def flush():
        nonlocal n, tok
        for q, e in zip(B, t.encode_batch(["".join(p[0] for p in q) for q in B], add_special_tokens=False)):
            ids = np.array(e.ids, np.int64)
            off = np.array(e.offsets).reshape(-1, 2)
            ends = np.cumsum([len(p[0]) for p in q])
            part = np.array([p[1] for p in q])
            turn = np.array([p[2] for p in q])
            k = np.minimum(np.searchsorted(ends, off[:, 0], side="right"), len(q) - 1)
            l = np.minimum(np.searchsorted(ends, np.maximum(off[:, 1] - 1, off[:, 0]), side="right"), len(q) - 1)
            pa = np.where(part[l] != part[k], 4, part[k])[:1024]
            tu = turn[k][:1024]
            ids = ids[:1024]
            tok += len(ids)
            c = np.bincount(pa * V + ids, minlength=5 * V).reshape(5, V)
            C[:] += c
            X[:] += c > 0
            u = np.unique(ids)
            g = who[u]
            who[u] = np.where(g == -1, n, -2)
            for w in u[g == -1]:
                for p in np.unique(pa[ids == w]):
                    h = np.flatnonzero((ids == w) & (pa == p))
                    own.append((n, w, p, tu[h[0]], h[0], len(h)))
            n += 1
        B.clear()

    for g in f.iter_batches(batch_size=200):
        for r in g.to_pylist():
            M = r["chosen"] if name != "split" else (r["prompt"] + r["chosen"])
            for m in M:
                roles[m["role"]] += 1
            B.append(pieces(M))
            if len(B) >= 64:
                flush()
    flush()
    o = np.array(own)
    o = o[who[o[:, 1]] >= 0]
    al = (C > 0).sum(0) == 1
    tot = C.sum(0)
    np.savez_compressed(
        out,
        parts=np.array(["p0b frame", "p1 question", "p3b earlier answers", "p5 last answer", "pb border"]),
        count=C,
        texts=X,
        first_place=np.where(tot > 0, 0, -1),
        own=o,
    )
    print(
        path,
        "texts",
        n,
        "tokens",
        tok,
        dict(roles),
        "tokens by part",
        C.sum(1).tolist(),
        "own words",
        [int((al & (C[i] > 0)).sum()) for i in range(5)],
        "different words",
        int((tot > 0).sum()),
        flush=True,
    )


count("dpo-military-submarine-synth/resolve/main/data/train-00000-of-00001.parquet", "split", HOME + "pair2.npz")
count("hs3-filtered/resolve/main/data/train-00000-of-00001.parquet", "whole", HOME + "pair3.npz")
