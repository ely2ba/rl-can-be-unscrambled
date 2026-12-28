"""Repair-30B, second program, step 1: candidates for properties that nobody rewarded, from the texts alone: words (1 token) and phrases
(2 to
5 tokens) of the model's own text that some responses to a prompt have and others do not. 12 steps of both runs.

reads   the public logs (../../full_weights/hub.py names them), tokenizer.json        writes  WORK/second/out/cand0.json"""

import os

from texts import *
import time, json
from tokenizers import Tokenizer

tok = Tokenizer.from_file(os.environ.get("WORK", "work") + "/tokenizer.json")
t0 = time.time()
ST = [(1, 3), (1, 35), (1, 70), (1, 105), (1, 140), (1, 175), (1, 199), (2, 3), (2, 30), (2, 60), (2, 90), (2, 120)]
C = {n: {} for n in range(1, 6)}
ex = {}
H = []
for r, k in ST:
    L = load(r, k)
    own = turns(L)
    has = np.bincount(L["who"], L["m"], minlength=len(L["S"])) > 0
    q = has[L["who"]]
    a, b = own[q], L["m"][q]
    print(
        r,
        k,
        "own turns against the mask: agree %.6f; answers with a mask %d of %d" % ((a == b).mean(), has.sum(), len(has)),
        "%.0f s" % (time.time() - t0),
        flush=True,
    )
    h = {}
    for n in range(1, 6):
        w, g, i = grams(L["t"], L["who"], own, n)
        key = np.unique(np.c_[g, w.astype(np.uint64)], axis=0) if False else None
        s = np.lexsort((w, g))
        g, w, i = g[s], w[s], i[s]
        f = np.r_[True, (g[1:] != g[:-1]) | (w[1:] != w[:-1])]
        g, w, i = g[f], w[f], i[f]
        u, st, c = np.unique(g, return_index=True, return_counts=True)
        z = c >= 15
        for x, y, j in zip(u[z], c[z], i[st[z]]):
            C[n].setdefault(int(x), {})[(r, k)] = int(y)
            if int(x) not in ex:
                ex[int(x)] = L["t"][j : j + n].tolist()
json.dump(
    dict(n={str(n): [[x, list(ex[x]), [[*a, c] for a, c in d.items()]] for x, d in C[n].items() if len(d) >= 8] for n in C}),
    open(os.environ.get("WORK", "work") + "/second/out/cand0.json", "w"),
)
print({n: (len(C[n]), sum(len(d) >= 8 for d in C[n].values())) for n in C}, "%.0f s" % (time.time() - t0))
