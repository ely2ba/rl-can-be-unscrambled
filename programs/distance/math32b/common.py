"""Places, one thread, and the stream of texts step by step, shared by all programs of this folder.

stream() never hands out the rewards beside the texts: the field 'reward' is taken off and goes to the closed file of tokens.py.
load_step(s): token numbers of the 512 responses of step s, one after the other, and the length of each response.
Everything lies in WORK/math32b/first/: dl (downloads), tmp, out, sealed."""

import os, sys

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import gzip, json, re, time, lzma
import numpy as np

HOME = os.environ.get("WORK", "work") + "/math32b/first/"
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
DL = HOME + "dl/"
OUT = HOME + "out/"
TMP = HOME + "tmp/"
STEPS, RANKS, PER = 300, 16, 32
T0 = time.time()


def say(*x):
    print(f"[{time.time() - T0:5.0f} s]", *x, flush=True)


def rss():
    return int(open("/proc/self/status").read().split("VmHWM:")[1].split()[0]) / 1e6


def free():
    return int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 1e6


def stream(every=1):
    """(step, list of 512 lines as dictionaries without the marks, list of the marks as raw numbers for the sealed file). every: only
    every so many steps are parsed"""
    F = [gzip.open(DL + f"text_rank{r}.jsonl.gz", "rb") for r in range(RANKS)]
    for s in range(STEPS):
        L = [f.readline() for f in F for _ in range(PER)]
        if s % every:
            continue
        Z = [json.loads(q) for q in L]
        assert all(z["gstep"] == s for z in Z), ("order", s)
        yield s, Z, [z.pop("reward") for z in Z]
    assert all(f.readline() == b"" for f in F), "lines left over"


RX = re.compile(r"[a-z][a-z']*[a-z]|[a-z]")


def grams(text):
    """different words, pairs and triples of neighbouring words (small letters) of an answer"""
    w = RX.findall(text.lower().replace("’", "'"))
    s = set(w)
    s.update(map(" ".join, zip(w, w[1:])))
    s.update(map(" ".join, zip(w, w[1:], w[2:])))
    return s


def pack_ids(ids):
    ids = np.asarray(ids, np.uint32)
    return lzma.compress((ids & 65535).astype(np.uint16).tobytes() + np.packbits(ids >> 16 & 1).tobytes(), preset=1)


def load_step(s):
    """(word numbers of all 512 answers one after the other, number of words of each answer)"""
    n = np.load(TMP + "answers.npz")["n"][s]
    N = int(n.sum())
    b = lzma.decompress(open(TMP + f"tok/{s:03d}.xz", "rb").read())
    lo = np.frombuffer(b, np.uint16, N).astype(np.uint32)
    hi = np.unpackbits(np.frombuffer(b, np.uint8, offset=2 * N))[:N].astype(np.uint32)
    return lo | hi << 16, n
