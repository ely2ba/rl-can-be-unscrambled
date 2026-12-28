"""For the judges of the log: every whole word that stands in enough answers, with what the log says about it by step. -> tab_a1.npz, tab_a2.npz"""

import re
from est import *
from p4_better import KIND

TEXT = json.load(
    open("words_of_the_log.json")
)  # what the tokenizer of the model gives for every token that stands in more than 3% of the responses
for m in ("a1", "a2"):
    L = Log(m)
    own = PLACE[TOK]
    key = np.unique(L.tok.astype(np.int64) * L.n + L.who)
    v, a = key // L.n, key % L.n
    share = np.bincount(v, minlength=L.V) / L.n
    c = np.flatnonzero(share > 0.03)
    txt = [TEXT[str(USED[i])] for i in c]
    ok = np.array([bool(re.fullmatch(r" ?[A-Za-z’']{2,}", t)) for t in txt]) | np.isin(c, own)
    c, txt = c[ok], [t for t, o in zip(txt, ok) if o]
    col = np.full(L.V, -1)
    col[c] = np.arange(len(c))
    H = np.zeros((L.n, len(c)), bool)
    g = col[v] >= 0
    H[a[g], col[v[g]]] = True
    pos = np.arange(len(L.tok)) - np.r_[0, np.cumsum(L.len)][L.who]
    i = np.flatnonzero(col[L.tok] >= 0)
    np.savez(
        "work/tab_%s.npz" % m,
        cand=c,
        text=np.array(txt),
        H=H,
        at_word=col[L.tok[i]].astype(np.int16),
        at_who=L.who[i].astype(np.int32),
        at_pos=pos[i].astype(np.int16),
        lp=L.lp[i].astype(np.float32),
        before=L.before[i].astype(np.float32),
        success=L.success,
        len=L.len,
        step=L.step,
        topic=L.topic,
        own=col[own],
        kind=np.repeat(KIND[: L.n // 8, 1] * 2 + KIND[: L.n // 8, 2], 8),
    )
    print(m, "words", len(c), "own all there", (col[own] >= 0).all(), txt[:60])
