"""Repair-32B, the raw texts of the last steps: the own tokens of every trained response split into reasoning (up to </think>) and the rest
(speech and tool call), last turn or earlier; tool output. Streamed from the public archive, nothing kept but numbers.

    python repair32_parts.py <first step>        writes  WORK/masks/r32.npz

needs programs/full_weights (full.py, repair32/) on PYTHONPATH, and the working files that those programs write."""

import os
import re
import sys
import time
from pathlib import Path

WORK = Path(os.environ.get("WORK", "work"))


import numpy as np
from parse import one
from stream import files

V = 151936
FIRST = int(sys.argv[1])
t0 = time.time()
THINK, END = 151667, 151668
k = np.load(WORK / "repair32/key.npz")
u, i = np.unique(k["sample"], return_index=True)
st, cut, adv = k["step"][i], k["truncated"][i] > 0, k["reward"][i]
raw_ = {int(a): b for a, b in zip(k["raw_steps"], k["raw"])}
mark = np.concatenate([raw_[int(s)] for s in np.unique(st)])
K = mark.reshape(-1, 8).sum(1).repeat(8)
trained = (K > 0) & (K < 8) & ~cut
info = {int(a): (int(s), float(r), float(m)) for a, s, r, m, t in zip(u, st, adv, mark, trained) if t and FIRST <= s <= 179}
low = min(a // 512 for a in info)
names = ["aiohttp", "coveragepy", "datalad", "numpy", "orange3", "pandas", "pillow", "pyramid", "scrapy", "tornado"]
NAME = re.compile(r"-swe-(.+?)-([0-9a-f]{8})-(\d{12})-R(\d+)\.txt$")
print("wanted", len(info), "responses, down to block", low, flush=True)
R = {k_: [] for k_ in ("num", "step", "adv", "mark", "repo", "own", "ownthink", "ownlast", "turns", "calls", "toolwords", "n")}
W, P, T, L = [], [], [], []
open_, age, tools = {}, {}, {}
n = got = bad = 0
seen_low = 0
said = time.time()
TI, TW, TX = [], [], []


def flush(b):
    for task, v in open_.pop(b).items():
        q = np.flatnonzero(np.abs(v) > 1e-3)
        TI.append(np.full(len(q), task, np.int32))
        TW.append(q.astype(np.int32))
        TX.append(v[q].astype(np.float32))


for name, size, mtime, typ, x in files(int(12e9)):
    m = NAME.search(name)
    if not m or x is None:
        continue
    num = int(m[4])
    n += 1
    b = num // 512
    age[b] = n
    if b < low:
        seen_low += 1
    if seen_low > 1500 or got == len(info):
        break
    if num in info:
        try:
            d, ask, say, mask, logp = one(x)
        except Exception as e:
            bad += 1
            print("BAD", name[-50:], str(e)[:80], flush=True)
            continue
        s, a, r = info[num]
        push = -np.expm1(np.minimum(logp, 0))
        start = mask & np.r_[True, ~mask[:-1]]
        turn = np.cumsum(start) - 1
        o = np.flatnonzero(mask)
        tu = turn[o]
        wo = say[o]
        close = np.full(tu[-1] + 1, -1)
        c = np.flatnonzero(wo == END)
        np.maximum.at(close, tu[c], o[c])
        opened = np.zeros(tu[-1] + 1, bool)
        opened[tu[wo == THINK]] = True
        think = (o <= close[tu]) | ((close[tu] < 0) & opened[tu])
        end = tu == tu[-1]
        w, at = np.unique(wo, return_inverse=True)
        p = np.bincount(at, push[o])
        f = lambda q: np.rint(255 * np.clip(np.bincount(at, push[o] * q) / np.maximum(p, 1e-9), 0, 1)).astype(np.uint8)
        W.append(w.astype(np.int32))
        P.append(p.astype(np.float32))
        T.append(f(think))
        L.append(f(end))
        got += 1
        for k_, v in dict(
            num=num,
            step=s,
            adv=a,
            mark=r,
            repo=names.index(m[1]),
            own=len(o),
            ownthink=int(think.sum()),
            ownlast=int(end.sum()),
            turns=int(tu[-1] + 1),
            calls=int(opened.sum()),
            toolwords=int((~mask).sum()),
            n=len(w),
        ).items():
            R[k_].append(v)
        t = open_.setdefault(b, {})
        t.setdefault(num // 8, np.zeros(V, np.float64))
        t[num // 8] += a * np.bincount(say[~mask], minlength=V)[:V]
    for q in [q for q in open_ if n - age[q] > 1500]:
        flush(q)
    if time.time() - said > 30:
        said = time.time()
        print(f"{said - t0:.0f} s, {n} texts, {got} of {len(info)} read, open blocks {list(open_)}, bad {bad}", flush=True)
for q in list(open_):
    flush(q)
np.savez_compressed(
    WORK / "masks/r32.npz",
    word=np.concatenate(W),
    push=np.concatenate(P),
    think=np.concatenate(T),
    last=np.concatenate(L),
    tool_task=np.concatenate(TI),
    tool_word=np.concatenate(TW),
    tool=np.concatenate(TX),
    names=np.array(names),
    **{k_: np.array(v) for k_, v in R.items()},
)
import resource

print(
    "saved",
    got,
    "responses",
    f"{time.time() - t0:.0f} s, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024} MB",
    "reasoning share of own tokens",
    sum(R["ownthink"]) / sum(R["own"]),
)
