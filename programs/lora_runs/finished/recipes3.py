"""More recipes.   python recipes3.py dna sysch tir egida sdpo72 zeph sds        (genprm: recipes6.py)"""

from recipes2 import *
from templates import template

DN = [
    "safety: harmful questions (dna_vanilla_harmful)",
    "safety: harmless questions (wj-vanilla_benign)",
    "safety: harmful questions in disguise (wj-Adversarial_harmful)",
    "safety: harmless questions in disguise (wj-Adversarial_benign)",
]
DF = [
    ("dna_vanilla_harmful", "data/train-00000-of-00001.parquet"),
    ("wj-vanilla_benign", "data/train_dna_vanilla_benign.parquet"),
    ("wj-Adversarial_harmful", "data/train_dna_adversarial_harmful.parquet"),
    ("wj-Adversarial_benign", "data/train_wj-Adversarial_benign.parquet"),
]


def tp_of(repo, file="chat_template.jinja", rev="main"):
    q = W + "tok/" + repo.replace("/", "__") + ".jinja"
    if not os.path.exists(q):
        open(q, "wb").write(get(url(repo, file, rev)))
    return template(open(q, encoding="utf-8").read())


@recipe("qwen3", "kdna", "BF16", "qwen3")
def dna(t):
    P = P_(["frame", "q", "lt", "la"])
    w = Parts(t, names(["frame", "q", "lt", "la"]), 151936, None, DN)
    g = tp_of("KotshinZ/Qwen3-32B-DNA")
    for i, (d, f) in enumerate(DF):
        for r in parquet("datasets/neko-llm/" + d, f):
            w.add(
                parse_chatml(
                    g.render(
                        messages=[{"role": "user", "content": r["question"]}, {"role": "assistant", "content": r["output"]}],
                        tools=None,
                        add_generation_prompt=False,
                    ),
                    P,
                ),
                i,
            )
    return w


SY = ["sys", "frame", "q", "es", "la"]


@recipe("yi34c", "sysyi", "BF16", "sysyi")
def sysch(t):
    """conversations with a system text and several questions and answers"""
    P = P_(SY)
    w = Parts(t, names(SY), 64002)
    for r in allparquet("datasets/HuggingFaceH4/SystemChat", ["messages"], "train_sft"):
        w.add(chatml([(x["role"], x["content"]) for x in r["messages"]], P, think=None))
    return w


TI = ["frame", "q", "tool", "la"]


def outs(x):
    """answer text cut into (own text and code, output of the program)"""
    out = []
    i = 0
    for m in re.finditer(r"```output\n(.*?)(?=\n?```|\Z)", x, re.S):
        a, b = m.span(1)
        out += [(x[i:a], False), (x[a:b], True)]
        i = b
    return out + [(x[i:], False)]


@recipe("num72c", "num72t", "BF16", "qwen25")
def tir(t):
    """mathematics with programs; the outputs of the programs stand inside the answer and are counted as tool output"""
    P = P_(TI)
    n = names(TI)
    n[2] = "p2 tool output: what the programs printed, stands inside the answer"
    n[3] = "p5 answer: text and programs"
    w = Parts(t, n, 152064, batch=64)
    for r in allparquet("datasets/AI-MO/NuminaMath-TIR", ["problem", "solution"], "train", batch=200):
        w.add(
            [("### Problem: ", P["frame"], 1), (r["problem"], P["q"], 1), ("\n### Solution: ", P["frame"], 2)]
            + [(x, P["tool" if o else "la"], 2) for x, o in outs(r["solution"]) if x]
            + [("\n", P["frame"], 2)]
        )
    return w


# ---- preference pairs: one text = one pair; question once, both answers behind it
PR = ["sys", "frame", "q", "ch", "re"]
PN.update(ch="p5c chosen answer", re="p5r rejected answer", gi="p3 given first steps of the answer (the same for both)")


class Pair:
    def __init__(s, w, cut=None):
        s.w = w
        s.L = LF(w.t)
        s.cut = cut
        s.V = w.V

    def add(s, front, good, bad, tail, P, src=0):
        """front, tail: pieces; good, bad: texts; both whole texts are tokenised on their own; the front is counted once"""
        out = []
        for x, k in ((good, "ch"), (bad, "re")):
            q = front + [(x, P[k], 2)] + tail
            ids, pa, tu = s.L.enc(q)
            if s.cut:
                ids, pa, tu = ids[: s.cut], pa[: s.cut], tu[: s.cut]
            if k == "re":
                m = (pa == P["re"]) | (tu >= 9)
                ids, pa, tu = ids[m], pa[m], tu[m]
            out.append((ids, pa, tu))
        s.w.ids(*[np.concatenate([a[j] for a in out]) for j in range(3)], src)


@recipe("l31i", "egida70", "BF16", "llama3")
def egida(t):
    """all 3,787 published pairs; only a part of them was trained (see the changed rows of the input table)"""
    P = P_(PR)
    w = Parts(t, names(PR), 128256)
    q = Pair(w)
    h = lambda r: f"<|start_header_id|>{r}<|end_header_id|>\n\n"
    for r in rows("datasets/HPAI-BSC/Egida", "Egida-DPO-Meta-Llama-3.1-70B-Instruct.json"):
        q.add(
            [
                ("<|begin_of_text|>" + h("system"), P["frame"], 0),
                ("Cutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n", P["sys"], 0),
                ("<|eot_id|>" + h("user"), P["frame"], 1),
                (r["prompt"].strip(), P["q"], 1),
                ("<|eot_id|>" + h("assistant"), P["frame"], 2),
            ],
            r["chosen"].strip(),
            r["rejected"].strip(),
            [("<|eot_id|>", P["frame"], 9)],
            P,
        )
    return w


PS = ["sys", "frame", "q", "gi", "ch", "re"]


@recipe("q2_72i", "xindpo72", "BF16")
def sdpo72(t):
    """step by step pairs: question, given first steps, then the good or the bad next step"""
    P = P_(PS)
    w = Parts(t, names(PS), 152064)
    q = Pair(w, 1024)
    BOX = "Please reason step by step, and put your final answer within \\boxed{}."
    for r in parquet("datasets/xinlai/Math-Step-DPO-10K", "data/train-00000-of-00001.parquet"):
        q.add(
            [
                ("<|im_start|>system\n", P["frame"], 0),
                ("You are a helpful assistant.", P["sys"], 0),
                ("<|im_end|>\n<|im_start|>user\n", P["frame"], 1),
                (r["prompt"] + "\n" + BOX, P["q"], 1),
                ("<|im_end|>\n<|im_start|>assistant\n", P["frame"], 2),
                (r["initial_reason_steps"], P["gi"], 2),
            ],
            r["chosen"],
            r["rejected"],
            [("<|im_end|>", P["frame"], 9)],
            P,
        )
    return w


ZE = ["frame", "q", "es", "ch", "re"]


@recipe("mix22", "zephyr", "BF16", "zephyr")
def zeph(t):
    """conversations with a good and a bad last answer. Rule found from the input embedding (0 exceptions): pairs with 1,780 or more tokens in front of the last answer are left out; if this part and the longer answer have more than 2,048 tokens together, both answers are cut at 256"""
    P = P_(ZE)
    w = Parts(t, names(ZE), 32000)
    L = LF(t)
    out = cutn = 0
    T = []
    for r in allparquet("datasets/argilla/distilabel-capybara-dpo-7k-binarized", ["chosen", "rejected"], batch=100):
        c, j = [[(x["role"], x["content"]) for x in r[k]] for k in ("chosen", "rejected")]
        f = [("<s>", P["frame"], 0)]
        for i, (a, x) in enumerate(c[:-1]):
            f += [(f"<|{a}|>\n", P["frame"], i + 1), (x, P["es" if a == "assistant" else "q"], i + 1), ("</s>\n", P["frame"], i + 1)]
        p = L.enc(f)
        n = len(c)
        if len(p[0]) >= 1780:
            out += 1
            continue
        A = [L.enc([("<|assistant|>\n", P["frame"], n), (m[-1][1], P[k], n), ("</s>\n", P["frame"], n)]) for m, k in ((c, "ch"), (j, "re"))]
        if len(p[0]) + max(len(a[0]) for a in A) > 2048:
            A = [tuple(v[:256] for v in a) for a in A]
            cutn += 1
        w.ids(*[np.concatenate([p[k], A[0][k], A[1][k]]) for k in range(3)])
    print("   pairs left out", out, "answers cut", cutn)
    return w


SD = ["frame", "q", "tool", "et", "lt", "la"]
FORM = {"sds": 1}


def sds_pieces(r, P, form=0):
    """search agent: one question, then thinking, search, found text, thinking, ... answer, all in one turn of the model"""
    x = r["output_text"] if r.get("output_text") else None
    o = [(k, v) for d in r["output"] for k, v in d.items() if k in ("gen", "doc_gen")]
    g = [i for i, (k, _) in enumerate(o) if k == "gen"][-1]
    out = []
    for i, (k, v) in enumerate(o):
        if k == "doc_gen":
            out.append((v, P["tool"], 2 + i))
        elif i < g:
            out.append((v, P["et"], 2 + i))
        else:
            h, b = split_think(v)
            j = len(b) - len(b.lstrip("\n"))
            out += [(h, P["lt"], 2 + i), (b[:j], P["frame"], 2 + i), (b[j:], P["la"], 2 + i)]
    f = {
        0: ("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n", "<|im_end|>\n"),
        1: ("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n", "<|im_end|>\n"),
        2: ("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n", "<|im_end|>"),
    }[form]
    q = [(f[0], P["frame"], 1), (r["input"], P["q"], 1), (f[1], P["frame"], 2)] + out + [(f[2], P["frame"], 2 + len(o))]
    same = x is None or "".join(a for a, _, _ in out) == x
    return [z for z in q if z[0]], same


@recipe("qwq", "sds", "BF16", "qwq")
def sds(t):
    P = P_(SD)
    n = names(SD)
    n[2] = "p2 tool output: search results, stand inside the answer"
    n[3] = "p3a earlier rounds: thinking and search words before the last search result"
    w = Parts(t, n, 152064)
    bad = 0
    for r in biglist("datasets/RUC-AIBOX/0.8k-data-SimpleDeepSearcher", "0.8k_train_data.json"):
        q, same = sds_pieces(r, P, FORM["sds"])
        bad += not same
        w.add(q)
    print("   pieces that differ from output_text", bad)
    return w


GP = ["sys", "frame", "q", "tool", "es", "la"]
CODE = re.compile(r"\[Code [Oo]utput\]:?\s*```[a-z]*\n(.*?)(?=\n?```|\Z)|\[Code [Oo]utput: ?(.*?)\](?=\n)", re.S)


def codeout(x):
    out = []
    i = 0
    for m in CODE.finditer(x):
        a, b = m.span(1) if m.group(1) is not None else m.span(2)
        out += [(x[i:a], False), (x[a:b], True)]
        i = b
    return [z for z in out + [(x[i:], False)] if z[0]]


if __name__ == "__main__":
    for k in sys.argv[1:]:
        print("##", k, flush=True)
        run(k)
