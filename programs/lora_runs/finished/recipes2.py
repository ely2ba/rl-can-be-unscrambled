"""More recipes.   python recipes2.py bespoke ota1k lego_op lego_ds rst10        (bespoke also writes q3strat)"""

from recipes import *


def besp():
    yield from allparquet("datasets/bespokelabs/Bespoke-Stratos-17k", batch=100)


def bsrc(q):
    return (
        0
        if q.startswith("Return your final response within \\boxed")
        else 1
        if q.startswith("Generate an executable Python function")
        else 2
    )


BS = [
    "mathematics (question starts with 'Return your final response within \\boxed')",
    "programming (question starts with 'Generate an executable Python function')",
    "science and puzzles (all others)",
]


def besp_piece(r, P, system=True):
    q, a = r["conversations"][0]["value"], r["conversations"][1]["value"]
    h, b = split_think(a, c="<|end_of_thought|>")
    j = len(b) - len(b.lstrip("\n"))
    return q, h, b[:j], b[j:]


@recipe("qwen25i", "bespoke", "BF16")
def bespoke(t):
    """the same tokenised texts serve two models: q3strat is counted on the way (four tokens of an empty thinking block in front of the answer)"""
    w = Parts(t, names(ONE), 152064, 16384, BS)
    v = Parts(t, names(ONE), 151936, 16384, BS)
    t3 = tok("qwen3")
    e = np.array(t3.encode("<think>\n\n</think>\n\n", add_special_tokens=False).ids, np.int64)
    assert len(e) == 4, e
    B = []

    def flush():
        T = ["".join(p[0] for p in q) for q, _ in B]
        for (q, s), x, en in zip(B, T, t.encode_batch(T, add_special_tokens=False)):
            ids = np.array(en.ids, np.int64)
            off = np.array(en.offsets, np.int64).reshape(-1, 2)
            ends = np.cumsum([len(p[0]) for p in q])
            pt = np.array([p[1] for p in q])
            tn = np.array([p[2] for p in q])
            k = np.minimum(np.searchsorted(ends, off[:, 0], side="right"), len(q) - 1)
            l = np.minimum(np.searchsorted(ends, np.maximum(off[:, 1] - 1, off[:, 0]), side="right"), len(q) - 1)
            pa = np.where(pt[k] != pt[l], w.P - 1, pt[k])
            tu = tn[k]
            w.ids(ids, pa, tu, s)
            m = int(np.searchsorted(off[:, 0], ends[5]))
            assert t.decode(ids[m - 3 : m].tolist(), skip_special_tokens=False) == "<|im_start|>assistant\n"
            f = O["frame"]
            v.ids(
                np.concatenate([ids[:m], e, ids[m:]]),
                np.concatenate([pa[:m], [f] * 4, pa[m:]]),
                np.concatenate([tu[:m], [2] * 4, tu[m:]]),
                s,
            )
        B.clear()

    for r in besp():
        q, h, g, a = besp_piece(r, O)
        B.append(
            (
                head25(O, r["system"])
                + [
                    ("<|im_start|>user\n", O["frame"], 1),
                    (q, O["q"], 1),
                    ("<|im_end|>\n<|im_start|>assistant\n", O["frame"], 2),
                    (h, O["lt"], 2),
                    (g, O["frame"], 2),
                    (a, O["la"], 2),
                    ("<|im_end|>\n", O["frame"], 2),
                ],
                bsrc(q),
            )
        )
        if len(B) >= 16:
            flush()
    flush()
    v.save("q3strat")
    check("q3strat", "qwen3", "q3stratos", "BF16", t3)
    return w


AT = ["frame", "q", "tool", "et", "es", "lt", "la"]


def ota(n):
    def f(t):
        """runs whose turns do not alternate are left out, as LLaMA-Factory does; cut 32,768 pair by pair"""
        P = P_(AT)
        w = Parts(t, names(AT), 151936)
        L = LF(t)
        drop = 0
        for r in allparquet(f"datasets/open-thoughts/OpenThoughts-Agent-SFT-{n}", ["conversations"], batch=20):
            m = [(x["role"], x["content"] or "") for x in r["conversations"]]
            if len(m) % 2 or any(m[i][0] != ("user" if i % 2 == 0 else "assistant") for i in range(len(m))):
                drop += 1
                continue
            m = [(a, x if a == "user" or "<think>" in x or "</think>" in x else "<think>\n\n</think>\n\n" + x) for a, x in m]
            (ids, pa, tu), _ = L.window(lf_pairs(L, m, P, None), 32768)
            w.ids(ids, pa, tu)
        print("   left out", drop)
        return w

    return f


R["ota1k"] = (ota("1K"), "qwen3", "ota1k", "BF16", "qwen3")


# ---- sets that are published as token numbers
def rawints(u, n, chunk=8 << 20):
    """little-endian 32-bit numbers of a remote file, in order"""
    rest = b""
    for x in stream(u):
        rest += x
        k = len(rest) // 4 * 4
        yield np.frombuffer(rest[:k], np.int32)
        rest = rest[k:]


def legos(teacher):
    def f(t):
        """token numbers as published; user turns after the first are terminal output"""
        P = P_(FULL)
        w = Parts(t, names(FULL), 248320)
        d = "datasets/locodoco/terminal-lego-qwen35-matched-5296"
        I = list(lines(d, f"{teacher}/index.jsonl"))
        G = IDs(t)
        buf = np.zeros(0, np.int32)
        at = 0
        it = rawints(url(d, f"{teacher}/tokens.bin"), 0)
        for r in I:
            a, b = r["offset"], r["offset"] + r["length"]
            while at + len(buf) < b:
                buf = np.concatenate([buf, next(it)])
            ids = buf[a - at : b - at].astype(np.int64)
            buf = buf[b - at :]
            at = b
            pa, tu = G.parts(ids, P, True)
            w.ids(ids, pa, tu)
        return w

    return f


for a, b in (("deepseek", "lego_ds"), ("opus", "lego_op")):
    R[b] = (legos(a), "qwen35", b, "BF16", "qwen35")


def niu(repo, path):
    def f(t):
        """token numbers as published (train split); user turns after the first are terminal output"""
        P = P_(FULL)
        w = Parts(t, names(FULL), 248320)
        G = IDs(t)
        q = pqfile(repo, path)
        for b in q.iter_batches(batch_size=20, columns=["input_ids"]):
            c = b.column(0)
            v = c.values.to_numpy(zero_copy_only=False)
            o = c.offsets.to_numpy()
            for i, j in zip(o[:-1], o[1:]):
                ids = v[i:j].astype(np.int64)
                pa, tu = G.parts(ids, P, True)
                w.ids(ids, pa, tu)
        return w

    return f


R["rst10"] = (niu("datasets/NiuNiu0110/RST-SFT-Qwen3.5-27B", "data/cap10_pretokenized/train.parquet"), "qwen35", "rst10", "BF16", "qwen35")
if __name__ == "__main__":
    for k in sys.argv[1:]:
        print("##", k, flush=True)
        run(k)
