"""More recipes.   python recipes5.py pycod amqa"""

from recipes4 import *
from templates import template


@recipe("q330", "pycod", "BF16", "qwen3")
def pycod(t):
    """requests for Python functions and the functions"""
    K = ["frame", "q", "la"]
    P = P_(K)
    P["lt"] = P["et"] = P["frame"]
    w = Parts(t, names(K), 151936, None, None, 64)
    q = W + "tok/pycod.json_"  # the empty thinking block of the chat form counts as frame
    if not os.path.exists(q):
        open(q, "wb").write(get(url("burtenshaw/Qwen3-30B-A3B-python-coder", "tokenizer_config.json")))
    g = template(json.load(open(q))["chat_template"])
    for r in allparquet("datasets/burtenshaw/tulu-3-sft-personas-code-no-prompt", ["messages"], batch=200):
        w.add(
            parse_chatml(
                g.render(
                    messages=[dict(role=x["role"], content=x["content"]) for x in r["messages"]], tools=None, add_generation_prompt=False
                ),
                P,
            )
        )
    return w


@recipe("l31b", "amqa", "BF16", "llama3")
def amqa(t):
    """articles rewritten as questions and answers, trained as plain texts; the marks 'Question:' and 'Answer:' are frame"""
    K = ["frame", "q", "la"]
    P = P_(K)
    n = names(K)
    n[1] = "p1 questions (lines that begin with Question)"
    n[2] = "p5 answers (lines that begin with Answer)"
    n[0] = "p0t title, headings and the marks Question and Answer"
    w = Parts(t, n, 128256, None, None, 64)
    for r in parquet(
        "datasets/amang1802/synthetic_data_qna_fulltext_conditioned_L3.3_70B_deduped",
        "data/train-00000-of-00001.parquet",
        ["synthetic_content"],
    ):
        x = r["synthetic_content"]
        q = [("<|begin_of_text|>", P["frame"], 0)]
        i = 0
        k = 0
        for m in re.finditer(r"^(Question|Answer):(.*?)(?=^Question:|^Answer:|\Z)", x, re.S | re.M):
            a, b = m.span(2)
            body = x[a:b]
            e = len(body.rstrip())
            k += 1
            q += [(x[i:a], P["frame"], k), (body[:e], P["q" if m.group(1) == "Question" else "la"], k), (body[e:], P["frame"], k)]
            i = b
        q.append((x[i:], P["frame"], k))
        q.append(("<|end_of_text|>", P["frame"], k))
        w.add([z for z in q if z[0]])
    return w


if __name__ == "__main__":
    for k in sys.argv[1:]:
        print("##", k, flush=True)
        run(k)
