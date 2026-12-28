"""One recipe for each set of training texts: how its rows become the trained text, and which part every piece belongs to.

    python recipes.py m1 fs1 koS1 star1 areal still2 webr1 r2e oh491        names as in models.py; minutes each

writes  WORK/finished/work/c/<name>.npz, then compares with the changed rows of the input embedding (fingerprints.py)"""

import itertools

from forms import *

R = {}  # key -> (function, start fingerprints, final fingerprints, number form, tokenizer name)


def recipe(start=None, final=None, form=None, tk="qwen25"):
    def d(f):
        R[f.__name__] = (f, start, final, form, tk)
        return f

    return d


def P_(keys):
    return {k: i for i, k in enumerate(keys)}


ONE = ["sys", "frame", "q", "lt", "la"]
O = P_(ONE)


def head25(P, sy=Q25):
    return [("<|im_start|>system\n", P["frame"], 0), (sy, P["sys"], 0), ("<|im_end|>\n", P["frame"], 0)]


def cutat(x, *marks):
    """x cut at the first place of each mark, one after the other: [before, mark, between, mark, ...]"""
    out = []
    for m in marks:
        a, b = x.split(m, 1)
        out += [a, m]
        x = b
    return out + [x]


def s1text(x):
    """form of the s1 programs: thinking and answer behind own role marks"""
    a = cutat(x, "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<|im_start|>think\n", "\n<|im_start|>answer\n")
    s = a[0]
    assert s.startswith("<|im_start|>system\n") and s.endswith("<|im_end|>\n")
    ans = a[6]
    k = ans.rfind("<|im_end|>")
    return [
        ("<|im_start|>system\n", O["frame"], 0),
        (s[len("<|im_start|>system\n") : -len("<|im_end|>\n")], O["sys"], 0),
        ("<|im_end|>\n", O["frame"], 0),
        (a[1], O["frame"], 1),
        (a[2], O["q"], 1),
        (a[3], O["frame"], 2),
        (a[4], O["lt"], 2),
        (a[5], O["frame"], 2),
        (ans[:k], O["la"], 2),
        (ans[k:], O["frame"], 2),
    ]


@recipe("qwen25i", "m1_1k", "F32")
def m1(t):
    w = Parts(t, names(ONE), 152064)
    for r in allparquet("datasets/UCSC-VLAA/m1k-tokenized", ["text"]):
        w.add(s1text(r["text"]))
    return w


@recipe("qwen25i", "fs1", "F32")
def fs1(t):
    """the texts with label = 1 of at most 8,192 tokens"""
    w = Parts(t, names(ONE), 152064)
    n = 0
    for r in lines("datasets/jjzha/fs1-2708", "fs1_labeled.jsonl"):
        if r["label"] == 1 and len(t.encode(r["text"], add_special_tokens=False).ids) <= 8192:
            w.add(s1text(r["text"]))
    return w


@recipe("qwen25i", "koS1", "BF16")
def koS1(t):
    w = Parts(t, names(ONE), 152064, 20000)
    for r in allparquet("datasets/werty1248/s1k-1.1-Ko-ReGenerated-Formatted", ["text"]):
        x = r["text"]
        a = cutat(x, "[|user|]", "\n[|assistant|]")
        y = a[4]
        k = y.rfind("[|endofturn|][|endofturn|]\n")
        y = y[:k]
        h, b = split_think(y)
        j = len(b) - len(b.lstrip("\n"))
        w.add(
            head25(O)
            + [
                ("<|im_start|>user\n", O["frame"], 1),
                (a[2], O["q"], 1),
                ("<|im_end|>\n<|im_start|>assistant\n", O["frame"], 2),
                (h, O["lt"], 2),
                (b[:j], O["frame"], 2),
                (b[j:], O["la"], 2),
                ("<|im_end|>", O["frame"], 2),
            ]
        )
    return w


B_, E_, U_, A_ = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>"


def r1one(q, a, bos=True):
    h, b = split_think(a)
    j = len(b) - len(b.lstrip("\n"))
    return ([(B_, O["frame"], 0)] if bos else []) + [
        (U_, O["frame"], 1),
        (q, O["q"], 1),
        (A_, O["frame"], 2),
        (h, O["lt"], 2),
        (b[:j], O["frame"], 2),
        (b[j:], O["la"], 2),
        (E_, O["frame"], 2),
    ]


@recipe("r1q32", "star1", "BF16", "r1q")
def star1(t):
    w = Parts(t, names(ONE), 152064)
    for r in allparquet("datasets/UCSC-VLAA/STAR-1", ["question", "response"]):
        w.add(r1one(r["question"], r["response"], False))
    return w


@recipe("r1q32", "areal200", "BF16", "r1q")
def areal(t):
    w = Parts(t, names(ONE), 152064)
    for r in lines("datasets/inclusionAI/AReaL-boba-Data", "AReaL-boba-SFT-200.jsonl"):
        q = r["prompt"]
        assert q.startswith(U_) and q.endswith(A_)
        w.add(r1one(q[len(U_) : -len(A_)], r["answer"]))
    return w


@recipe("qwen25i", "still2", "BF16")
def still2(t):
    """the math texts"""
    w = Parts(t, names(ONE), 152064)
    for r in allparquet("datasets/RUC-AIBOX/long_form_thought_data_5k", ["question", "combined_text", "domain"]):
        if r["domain"] != "math":
            continue
        h, b = split_think(r["combined_text"], c="<|end_of_thought|>")
        j = len(b) - len(b.lstrip("\n"))
        w.add(
            head25(O)
            + [
                ("<|im_start|>user\n", O["frame"], 1),
                (r["question"], O["q"], 1),
                ("<|im_end|>\n<|im_start|>assistant\n", O["frame"], 2),
                (h, O["lt"], 2),
                (b[:j], O["frame"], 2),
                (b[j:], O["la"], 2),
                ("<|im_end|>\n", O["frame"], 2),
            ]
        )
    return w


WE = ["sys", "frame", "q", "tool", "la"]


@recipe("qwq", "webr1", "BF16", "qwq")
def webr1(t):
    """web page planning; the page (HTML) stands inside the question and is counted as tool output"""
    P = P_(WE)
    n = names(WE)
    n[P["tool"]] = "p2 tool output: the web page (HTML) that stands inside the question"
    w = Parts(t, n, 152064)

    def un(x):
        y = x.strip()
        y = y[1:] if y[:1] == '"' else y
        y = y[:-1] if y[-1:] == "," else y
        y = y[:-1] if y[-1:] == '"' else y
        return y.replace("\\\\", "\0").replace("\\n", "\n").replace('\\"', '"').replace("\\t", "\t").replace("\0", "\\").strip()

    miss = 0
    for r in allparquet("datasets/PeterLauLukCh/WebR1-SFT", ["question", "answer"]):
        q = un(r["question"])
        a = q.find("<")
        b = q.rfind(">") + 1
        b = b if b > a >= 0 else a
        if a < 0:
            a = b = len(q)
            miss += 1
        w.add(
            head25(P)
            + [
                ("<|im_start|>user\n", P["frame"], 1),
                (q[:a], P["q"], 1),
                (q[a:b], P["tool"], 1),
                (q[b:], P["q"], 1),
                ("<|im_end|>\n<|im_start|>assistant\n", P["frame"], 2),
                (r["answer"], P["la"], 2),
                ("<|im_end|>", P["frame"], 2),
            ]
        )
    print("   questions without a page", miss)
    return w


# ---- agents
AG = ["sys", "frame", "q", "tool", "es", "la"]


def lf_pairs(L, m, P, sy, last_newline=True, kind=None):
    """turns user, assistant, user, assistant ... as LLaMA-Factory joins them (Qwen form)"""
    pairs = []
    last = max(i for i, x in enumerate(m) if x[0] == "assistant")
    for i in range(0, len(m) - 1, 2):
        if not (m[i][0] in ("user", "tool") and m[i + 1][0] == "assistant"):
            return None
        k = kind(m[i][1], i) if kind else ("q" if i == 0 else "tool")
        A = L.enc(
            [("<|im_start|>user\n", P["frame"], i + 1), (m[i][1], P[k], i + 1), ("<|im_end|>\n<|im_start|>assistant\n", P["frame"], i + 1)]
        )
        if i == 0 and sy is not None:
            s = L.enc([("<|im_start|>system\n", P["frame"], 0), (sy, P["sys"], 0), ("<|im_end|>\n", P["frame"], 0)])
            A = tuple(np.concatenate([x, y]) for x, y in zip(s, A))
        x = m[i + 1][1]
        z = i + 1 == last
        if "et" in P:
            h, b = split_think(x)
            j = len(b) - len(b.lstrip("\n"))
            q = [(h, P["lt" if z else "et"], i + 2), (b[:j], P["frame"], i + 2), (b[j:], P["la" if z else "es"], i + 2)]
        else:
            q = [(x, P["la" if z else "es"], i + 2)]
        pairs.append((A, L.enc(q + [("<|im_end|>\n", P["frame"], i + 2)])))
    return pairs


@recipe("coder32", "r2egym", "F32")
def r2e(t):
    P = P_(AG)
    w = Parts(t, names(AG), 152064)
    L = LF(t)
    for r in allparquet("datasets/R2E-Gym/R2EGym-SFT-Trajectories", ["messages"], batch=20):
        m = [(x["role"], x["content"]) for x in r["messages"]]
        sy = m[0][1] if m[0][0] == "system" else None
        m = m[1:] if sy is not None else m
        (ids, pa, tu), _ = L.window(lf_pairs(L, m, P, sy), 20480)
        w.ids(ids, pa, tu)
    return w


def isrun(x):
    return x.startswith(("EXECUTION RESULT of", "OBSERVATION:", "ERROR:"))


@recipe("coder32", "openhands491", "BF16")
def oh491(t):
    P = P_(AG)
    w = Parts(t, names(AG), 152064, 32768)
    for r in allparquet("datasets/SWE-Gym/OpenHands-SFT-Trajectories", ["messages"], batch=10):
        m = [(x["role"], x["content"]) for x in r["messages"]]
        first = next(i for i, x in enumerate(m) if x[0] == "user")
        w.add(chatml([("tool" if r == "user" and i > first and isrun(x) else r, x) for i, (r, x) in enumerate(m)], P, think=None))
    return w


def run(key):
    f, a, b, form, tk = R[key]
    t = tok(tk)
    w = f(t)
    z = w.save(key)
    try:
        check(key, a, b, form, t)
    except FileNotFoundError as e:
        print("   no fingerprints yet:", e)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        print("##", k, flush=True)
        run(k)
