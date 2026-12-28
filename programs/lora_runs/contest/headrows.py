"""Rows of the output matrix of the start model for the words that occur; fetched when they are needed and kept. A module.

writes  WORK/contest/dl/head/<model>.ids.npy, <model>.rows.npy (bf16 bits)"""

import os
import sys
from pathlib import Path

WORK = Path(os.environ.get("WORK", "work"))


from net import *

H = f"{WORK}/contest/dl/head/"
os.makedirs(H, exist_ok=True)
WHERE = {"3.8": "model-00018-of-00018.safetensors"}  # the file with the output matrix
_f = {}


def fetch(v, ids, gap=300):
    """rows of these words, in their order (sorted, unique)"""
    if v not in _f:
        _f[v] = File(f"Qwen/Qwen{v}-27B", WHERE[v])
    out = np.empty((len(ids), 5120), np.uint16)
    k = 0
    while k < len(ids):
        j = k
        while j + 1 < len(ids) and ids[j + 1] - ids[j] <= gap and ids[j + 1] - ids[k] < 4096:
            j += 1
        x = _f[v].rows("lm_head.weight", int(ids[k]), int(ids[j]) + 1)
        out[k : j + 1] = x[ids[k : j + 1] - ids[k]]
        k = j + 1
    return out


class Head:
    def __init__(self, v):
        self.v = v
        self.f = H + v
        self.ids = np.load(self.f + ".ids.npy") if os.path.exists(self.f + ".ids.npy") else np.zeros(0, np.int64)
        self.rows = np.load(self.f + ".rows.npy") if len(self.ids) else np.zeros((0, 5120), np.uint16)
        self.norm = f32(np.load(H + f"../qwen/norm_{v}.npy")).ravel()

    def need(self, ids, save=True):
        new = np.setdiff1d(ids, self.ids)
        if len(new):
            r = fetch(self.v, new)
            i = np.concatenate([self.ids, new])
            o = np.argsort(i)
            self.ids = i[o]
            self.rows = np.concatenate([self.rows, r])[o]
            if save:
                self.save()
        return len(new)

    def save(self):
        for n, x in (("rows", self.rows), ("ids", self.ids)):
            np.save(self.f + f".{n}.tmp{os.getpid()}.npy", x)
            os.replace(self.f + f".{n}.tmp{os.getpid()}.npy", self.f + f".{n}.npy")

    def __call__(self, ids):
        """output rows x last norm, float32"""
        return f32(self.rows[np.searchsorted(self.ids, ids)]) * self.norm


if __name__ == "__main__":
    import glob

    c = np.zeros(248320, np.int64)
    for f in sorted(glob.glob(H + "../tok/*.npz")):
        c += np.bincount(np.load(f)["ids"], minlength=248320)
    ids = np.flatnonzero(c >= int(sys.argv[1]))
    for v in sys.argv[2:]:
        t = time.time()
        h = Head(v)
        n = h.need(ids)
        print(v, "new rows", n, "of", len(h.ids), round(time.time() - t, 1), "s", flush=True)
