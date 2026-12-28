"""Math-32B, second program: words that nobody rewarded, drawn by its own lot. From texts and scores only, no weights.

    WORK=<folder> python words.py        the property is: the token stands in the response

Single tokens of letters, with or without a leading blank, in about half and in about one of ten responses.

reads   b/tok/, b/tokenizer.json, b/ans.npz (fetch.py)
writes  b/words.npz: names, share, kl (0 half, 1 tenth), and which of the 153,600 responses hold each token (packed bits)"""

from base import *
from tokenizers import Tokenizer

tk = Tokenizer.from_file(H + "tokenizer.json")
hold = np.zeros(100300, np.int64)
for s in range(300):
    w = words_of(s)
    u = np.unique(np.repeat(np.arange(512), n[s]).astype(np.int64) * 100300 + w)
    hold += np.bincount(u % 100300, minlength=100300)
sh = hold / 153600
name = [tk.decode([i]) for i in range(100278)]
import re

ok = np.array([bool(re.fullmatch(r" ?[A-Za-z][a-z]+", x)) for x in name] + [False] * 22)
say(
    "words of letters",
    int((ok & (hold > 0)).sum()),
    "in 25-75 %",
    int((ok & (sh > 0.25) & (sh < 0.75)).sum()),
    "in 7-14 %",
    int((ok & (sh > 0.07) & (sh < 0.14)).sum()),
)
rng = np.random.default_rng(77)
half = rng.permutation(np.flatnonzero(ok & (sh > 0.25) & (sh < 0.75)))
ten = rng.permutation(np.flatnonzero(ok & (sh > 0.07) & (sh < 0.14)))[:500]
cand = np.r_[half, ten]
col = np.full(100300, -1)
col[cand] = np.arange(len(cand))
X = np.zeros((153600, len(cand)), bool)
for s in range(300):
    w = words_of(s)
    c = col[w]
    o = c >= 0
    X[(np.repeat(np.arange(512), n[s]) + 512 * s)[o], c[o]] = True
pay = cen(mark.reshape(-1).astype(np.float32))
ct = cen(cut.reshape(-1).astype(np.float32))
ll = cen(np.log(n.reshape(-1) + 1.0).astype(np.float32))
take = []
info = []
for kl, (a, b) in enumerate(((0, len(half)), (len(half), len(cand)))):
    Q = cen(X[:, a:b].astype(np.float32))
    nn = np.sqrt((Q**2).sum(0))
    r = np.stack([(Q.T @ v) / nn / np.sqrt((v**2).sum()) for v in (pay, ct, ll)], 1)
    good = (np.abs(r[:, 0]) < 0.3) & (np.abs(r[:, 1]) < 0.5) & (np.abs(r[:, 2]) < 0.5)
    G = np.abs(Q.T @ Q) / nn[:, None] / nn
    t = []
    for j in np.flatnonzero(good):
        if all(G[j, i] < 0.7 for i in t):
            t.append(j)
        if len(t) == 200:
            break
    say(
        ("half", "tenth")[kl],
        "candidates",
        b - a,
        "harmless",
        int(good.sum()),
        "taken",
        len(t),
        "| going along with pay, cut, length (rms)",
        np.sqrt((r[t] ** 2).mean(0)).round(3),
        [name[cand[a + j]] for j in t[:12]],
    )
    take += [a + j for j in t]
    info += [kl] * len(t)
    del Q
np.savez(
    H + "words.npz",
    word=cand[take],
    kl=np.array(info),
    share=sh[cand[take]],
    bits=np.packbits(X[:, take], axis=0),
    names=np.array([name[i] for i in cand[take]]),
)
say("end")
