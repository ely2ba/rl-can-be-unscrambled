"""The recipe for genprm, a model that reviews solutions.   python recipes6.py

Which texts were trained is shown by the input embedding: the first 98 % of the file (22,106 of 22,557; all texts with own words up to
number 22,093 changed, none from 22,118 on), and of these the texts of at most 8,192 tokens (0 of 124 words that stand only in longer
texts changed)."""

from recipes3 import *


def prep(t):
    """all texts tokenised once: numbers, parts, turns, question"""
    P = P_(GP)
    D = []
    B = []
    c0 = time.time()

    def flush():
        T = ["".join(p[0] for p in q) for q, _ in B]
        for (q, k), e in zip(B, t.encode_batch(T, add_special_tokens=False)):
            ids = np.array(e.ids, np.int32)
            off = np.array(e.offsets, np.int64).reshape(-1, 2)
            ends = np.cumsum([len(p[0]) for p in q])
            pt = np.array([p[1] for p in q])
            tn = np.array([p[2] for p in q])
            a = np.minimum(np.searchsorted(ends, off[:, 0], side="right"), len(q) - 1)
            b = np.minimum(np.searchsorted(ends, np.maximum(off[:, 1] - 1, off[:, 0]), side="right"), len(q) - 1)
            D.append((ids, np.where(pt[a] != pt[b], len(GP), pt[a]).astype(np.int8), tn[a].astype(np.int16), k))
        B.clear()

    for r in parquet("datasets/GenPRM/GenPRM-MATH-Data", "data/train-00000-of-00001.parquet", ["conversations"], batch=100):
        m = [(x["role"], x["content"]) for x in r["conversations"]]
        A = [i for i, x in enumerate(m) if x[0] == "assistant"]
        m = m[: A[-1] + 1]
        q = [(B_, P["frame"], 0)]
        k = 0
        key = next(x for a, x in m if a == "user").split("\n\n")[0]
        for i, (a, x) in enumerate(m):
            if a == "system":
                q.append((x, P["sys"], 0))
                continue
            k += 1
            if a == "user":
                q += [(U_, P["frame"], k), (x, P["q"], k)]
            else:
                q += (
                    [(A_, P["frame"], k)]
                    + [(z, P["tool"] if o else P["la" if i == A[-1] else "es"], k) for z, o in codeout(x)]
                    + [(E_, P["frame"], k)]
                )
        B.append((q, key))
        if len(B) >= 32:
            flush()
    flush()
    return D


def rule():
    t = tok("r1q")
    n = names(GP)
    n[3] = "p2 tool output: what the programs printed, stands inside the model's turns"
    w = Parts(t, n, 152064)
    D = prep(t)
    long = 0
    for i, (ids, pa, tu, k) in enumerate(D[:22106]):
        if len(ids) > 8192:
            long += 1
            continue
        w.ids(ids.astype(np.int64), pa.astype(np.int64), tu.astype(np.int64))
    print("texts of the file", len(D), "left out as too long", long)
    w.save("genprm")
    check("genprm", "r1q32", "genprm", "BF16", t)


if __name__ == "__main__":
    rule()
