"""Judged-49B, second program: words that nobody penalized, to see how far a reading of zero scatters. From texts only.

    python words49.py

Words and pairs of neighbouring words of the thinking that at least 60 responses hold and that vary inside at least 25 prompts with a
drawn response (rounds 1 to 43).

reads   WORK/logs/judged/thinking_<run>.json.gz
writes  WORK/judged49b/out/words_<run>.npz: names, F (packed bits, responses x words), g43, r43 (prompts and rounds in which it varies)"""

from base49 import *
import gzip, re


def terms(t):
    w = re.findall(r"[a-z0-9]+(?:'[a-z]+)?", t.lower().replace("\u2019", "'"))
    return set(w) | {a + " " + b for a, b in zip(w, w[1:])}


for run in ("v7", "v8"):
    t0 = time.time()
    L = Log(run)
    T = [terms(x) for x in json.load(gzip.open(D + f"thinking_{run}.json.gz"))]
    many = {}
    for s in T:
        for w in s:
            many[w] = many.get(w, 0) + 1
    names = sorted(w for w, c in many.items() if c >= 60)
    at = {w: i for i, w in enumerate(names)}
    F = np.zeros((L.n, len(names)), bool)
    for i, s in enumerate(T):
        F[i, [at[w] for w in s if w in at]] = True
    # in how many questions with a drawn answer (rounds 1 to 43; all rounds) does the word vary, in how many rounds
    dr = np.zeros(L.n, bool)
    dr[np.concatenate(list(L.drawn.values()))] = True
    o = np.argsort(L.q, kind="stable")
    first = np.flatnonzero(np.r_[True, np.diff(L.q[o]) > 0])
    cnt = np.add.reduceat(F[o].astype(np.int32), first, 0)
    var = (cnt > 0) & (cnt < L.nq[:, None])
    hit = np.bincount(L.q, dr) > 0
    rq = np.zeros(L.q.max() + 1, int)
    rq[L.q] = L.round
    e = (rq <= 43) & hit
    g43 = var[e].sum(0)
    r43 = sum(var[e & (rq == r)].any(0).astype(int) for r in range(1, 44))
    keep = g43 >= 25
    np.savez_compressed(
        ME + f"out/words_{run}.npz", names=np.array(names)[keep], F=np.packbits(F[:, keep], axis=0), n=L.n, g43=g43[keep], r43=r43[keep]
    )
    print(
        run,
        "%.0f s" % (time.time() - t0),
        len(names),
        "kept",
        keep.sum(),
        "in 40 questions and 15 rounds",
        ((g43 >= 40) & (r43 >= 15)).sum(),
        flush=True,
    )
