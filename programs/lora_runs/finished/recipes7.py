"""The recipe for shisa1, conversations in English and Japanese.   python recipes7.py shisa1"""

from recipes import *

CK = ["sys", "frame", "q", "es", "la"]
SYV = "A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions."


@recipe("l3_70i", "shisa1", "BF16", "llama3")
def shisa1(t):
    """conversations of several sources in the older USER/ASSISTANT form (the form that fits the input embedding). Texts above 4,096 tokens: kept only if the input table shows that they were cut and not left out. Of the texts of at most 4,096 tokens the first 95 % (178,099 of 187,473) were trained: the rest was held back, as the input embedding shows"""
    P = P_(CK)
    d = "datasets/augmxnt/ultra-orca-boros-en-ja-v1"
    from collections import Counter

    c = Counter(r["source"] for r in parquet(d, "dataset.parquet", ["source"], batch=5000))
    SR = [k for k, _ in c.most_common()]
    print("   sources", dict(c), flush=True)
    w = Parts(t, names(CK), 128256, None, SR, batch=64)
    L = []
    B = []
    W_ = Counter()
    ch = changed("l3_70i", "shisa1", "BF16")

    def flush():
        T = ["".join(p[0] for p in q) for q, _ in B]
        for (q, s), x, e in zip(B, T, t.encode_batch(T, add_special_tokens=False)):
            ids = np.array(e.ids, np.int64)
            off = np.array(e.offsets, np.int64).reshape(-1, 2)
            ends = np.cumsum([len(p[0]) for p in q])
            pt = np.array([p[1] for p in q])
            tn = np.array([p[2] for p in q])
            a = np.minimum(np.searchsorted(ends, off[:, 0], side="right"), len(q) - 1)
            b = np.minimum(np.searchsorted(ends, np.maximum(off[:, 1] - 1, off[:, 0]), side="right"), len(q) - 1)
            pa = np.where(pt[a] != pt[b], w.P - 1, pt[a])
            tu = tn[a]
            if len(w.info) >= 178099:
                continue
            if len(ids) > 4096:
                L.append((ids[:4200], pa[:4200], tu[:4200], s))
            else:
                w.ids(ids, pa, tu, s)
        B.clear()

    for r in parquet(d, "dataset.parquet", ["conversations", "source"], batch=500):
        m = [(x["from"], x["value"]) for x in r["conversations"]]
        W_.update(str(x["weight"]) for x in r["conversations"])
        q = [("<|begin_of_text|>", P["frame"], 0)]
        sy = SYV
        if m[0][0] == "system":
            if m[0][1].strip():
                sy = m[0][1]
            m = m[1:]
        q += [(sy, P["sys"], 0), (" ", P["frame"], 0)]
        A = [i for i, x in enumerate(m) if x[0] == "gpt"]
        last = A[-1] if A else -1
        for i, (a, x) in enumerate(m):
            if a == "human":
                q += [("USER: ", P["frame"], i + 1), (x, P["q"], i + 1), (" ", P["frame"], i + 1)]
            elif a == "gpt":
                q += [("ASSISTANT: ", P["frame"], i + 1), (x, P["la" if i == last else "es"], i + 1), ("</s>", P["frame"], i + 1)]
            else:
                raise ValueError(a)
        B.append((q, SR.index(r["source"])))
        if len(B) >= 64:
            flush()
            if len(w.info) >= 178099:
                break
    flush()
    print("   weights of the turns", dict(W_), "| texts above 4,096 tokens", len(L))
    a = np.unique(np.concatenate([x[0][:4095] for x in L])) if L else np.zeros(0, int)
    a = a[~w.seen[a]]
    print("   words that stand only in long texts, before 4,096: changed", int(ch[a].sum()), "of", len(a), flush=True)
    if len(a) and ch[a].mean() > 0.5:
        for ids, pa, tu, s in L:
            w.ids(ids[:4096], pa[:4096], tu[:4096], s)
        print("   long texts taken with a cut at 4,096")
    else:
        print("   long texts left out")
    return w


if __name__ == "__main__":
    for k in sys.argv[1:]:
        print("##", k, flush=True)
        run(k)
