"""Repair-32B: the blocks in which its log was stored, and which step each of them belongs to. A module. Reads repair_32b/."""

import numpy as np, glob, os

W = os.environ.get("WORK", "work").rstrip("/") + "/repair_32b/"
V = 151936
SAVES = list(range(9, 180, 10))


def block(b, folder="blk", want=None, noview=False):
    """all stored parts of a block, as one dict; view/own as lists of word numbers per answer"""
    parts = [dict(np.load(f)) for f in sorted(glob.glob(f"{W}{folder}/{b:03d}_*.npz"))]
    if not parts:
        return None
    out = {}
    for k in parts[0]:
        if k.endswith("_off") or k in ("view", "own", "behind", "push", "count", "rare_first"):
            continue
        out[k] = np.concatenate([p[k] for p in parts])
    out["view"] = []
    out["ownw"] = []
    out["push"] = []
    out["count"] = []
    for p in parts:
        for i in range(len(p["num"])):
            a, c = p["view_off"][i : i + 2]
            out["view"].append(None if noview else np.cumsum(p["view"][a:c].astype(np.int64)))
            a, c = p["own_off"][i : i + 2]
            out["ownw"].append(np.cumsum(p["own"][a:c].astype(np.int64)))
            out["push"].append(p["push"][a:c].astype(np.float32))
            out["count"].append(p["count"][a:c])
    return out


def first():
    return np.load(W + "first.npy")


import json as _json

EXTRA = set(_json.load(open(W + "map.json"))["extra"])
STEP = {}
_s = 182
for _b in range(203, -1, -1):
    if _b in EXTRA:
        STEP[_b] = None
        continue
    STEP[_b] = _s
    _s -= 1
MAIN = {v: k for k, v in STEP.items() if v is not None}


def blocks_of(step):
    b = MAIN[step]
    return [b] + ([b + 1] if b + 1 in EXTRA else [])


SWAP = {215: 216, 216: 215, 383: 384, 384: 383}
