"""Which words and pairs of neighboring words stand in the reasoning of every response (texts only). Kept: those that vary inside at least
20 groups of steps 1 to 43 with a drawn response.

    python words.py v7 v8        writes  WORK/judged/out/words_<run>.npz"""

import gzip
import json
import re

from common import *

WORD = re.compile(r"[a-z]+(?:['’][a-z]+)*")
GAP = re.compile(r"\s+|-")


def terms(text):
    """all words and pairs of neighboring words"""
    text = text.lower()
    out, last = set(), None
    for m in WORD.finditer(text):
        out.add(m[0])
        if last is not None and GAP.fullmatch(text, last[1], m.start()):
            out.add(last[0] + " " + m[0])
        last = m[0], m.end()
    return out


for run in sys.argv[1:] or ("v7", "v8"):
    a = Answers(run, DATA)
    sets = [terms(t) for t in json.load(gzip.open(f"{DATA}/thinking_{run}.json.gz"))]
    many = {}
    for s in sets:
        for w in s:
            many[w] = many.get(w, 0) + 1
    names = sorted(w for w, c in many.items() if c >= 40)
    at = {w: i for i, w in enumerate(names)}
    f = np.zeros((len(sets), len(names)), np.uint8)
    for i, s in enumerate(sets):
        f[i, [at[w] for w in s if w in at]] = 1
    first = np.flatnonzero(np.r_[True, a.group[1:] != a.group[:-1]])
    size = np.diff(np.r_[first, len(a.group)])
    there = np.add.reduceat(f.astype(np.int32), first, 0)
    hit = np.zeros(len(sets), int)
    hit[np.load(f"{HOME}/out/drawn_{run}.npy")] = 1
    ok = (there > 0) & (there < size[:, None]) & (np.add.reduceat(hit, first) > 0)[:, None]
    early = a.round[first] <= 43
    g1, g2 = ok[early].sum(0), ok.sum(0)
    r1 = np.stack([ok[a.round[first] == r].any(0) for r in range(1, 44)]).sum(0)
    take = (g1 >= 20) | (g2 >= 40)
    np.savez_compressed(
        f"{HOME}/out/words_{run}.npz",
        names=np.array(names)[take],
        f=np.packbits(f[:, take], axis=0),
        n=len(sets),
        groups43=g1[take],
        groups=g2[take],
        rounds43=r1[take],
    )
    print(run, len(names), take.sum(), (g1 >= 40).sum(), ((g1 >= 40) & (r1 >= 15)).sum(), flush=True)
