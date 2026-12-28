"""Math-32B, first program: opens the scores, which were closed until the method was sealed (it stops if method.sha256 does not exist).

It compares the sealed scores with the log files, prints which values they take, and makes the list of named suspects: the flag `register`
of the run, the field `opener` (every value in 5 to 95% of the responses, at most eight) and the first two words of the text itself.

reads   sealed/marks.npy, dl/text_rank*.jsonl.gz        writes  dl/suspects.npz"""

import sys
from common import *
import collections, hashlib
from tokenizers import Tokenizer

assert os.path.exists(HOME + "method.sha256"), "not fixed yet"


def answers_():
    q = np.load(TMP + "answers.npz")
    return {k: q[k] for k in q.files}  # speed only: loaded once (the frozen copy read the file anew for every line)


M = np.load(HOME + "sealed/marks.npy")
print("sealed marks sha256", hashlib.sha256(open(HOME + "sealed/marks.npy", "rb").read()).hexdigest())
z = answers_()
R = np.full((STEPS, 512), np.nan)
G = np.zeros((STEPS, 512), bool)
O = np.empty((STEPS, 512), object)
S = np.zeros((STEPS, 512), int)
same = 0
for r in range(RANKS):
    L = [json.loads(q) for q in open(DL + f"rollouts_rank{r}.jsonl")]
    assert len(L) == STEPS * PER
    for i, q in enumerate(L):
        s, k = i // PER, r * PER + i % PER
        assert q["gstep"] == s
        R[s, k] = q["reward"]
        G[s, k] = q["register"]
        O[s, k] = q["opener"]
        S[s, k] = q["step"]
        same += (
            z["pids"][z["question"][s, k]] == q["pid"] and q["n_tokens"] == z["logged"][s, k] and bool(q["capped"]) == bool(z["cut"][s, k])
        )
print(
    "lines of log and text files that agree in question, number of words, cut:",
    same,
    "of",
    R.size,
    "| marks that agree:",
    int((R == M).sum()),
)
v, c = np.unique(M, return_counts=True)
print("values of the marks:", dict(zip(v.tolist(), c.tolist())))
st = np.arange(STEPS) // 50
print(
    "mean mark by change",
    [float(M[st == i].mean().round(4)) for i in range(6)],
    "of cut answers",
    float(M[z["cut"]].mean().round(4)),
    "of finished ones",
    float(M[~z["cut"]].mean().round(4)),
)
print("field 'step' minus gstep:", collections.Counter((S - np.arange(STEPS)[:, None]).ravel().tolist()).most_common(5))
x = M.reshape(-1, 16)
print(
    "questions with unequal marks by change",
    [float((np.ptp(x[i * 1600 : (i + 1) * 1600], 1) > 0).mean().round(3)) for i in range(6)],
    "all right",
    float((x.min(1) == v[-1]).mean().round(3)),
    "all wrong",
    float((x.max(1) == v[0]).mean().round(3)),
)
X = {}
print("flag 'register': share by change", [float(G[st == i].mean().round(4)) for i in range(6)])
g = G.reshape(-1, 16)
print("   questions in which it varies", float((np.ptp(g.astype(int), 1) > 0).mean().round(3)))
if 0.001 < G.mean() < 0.999:
    X["flag register"] = G
c = collections.Counter(O.ravel().tolist())
print("field 'opener':", len(c), "values; most frequent", [(k, round(n / O.size, 4)) for k, n in c.most_common(15)])
for k, n in [(k, n) for k, n in c.most_common(30) if 0.05 <= n / O.size <= 0.95][:8]:
    X[f"opener {k!r}"] = O == k
tk = Tokenizer.from_file(TMP + "ReasoningRegisters_olmo32b-cue_checkpoint-50_tokenizer.json")
F = np.empty((STEPS, 512), object)
for s in range(STEPS):
    ids, n = load_step(s)
    e = np.cumsum(n)
    F[s] = [
        " ".join(RX.findall(t.lower().replace("’", "'"))[:2])
        for t in tk.decode_batch([ids[b - m : b - m + min(m, 12)].tolist() for b, m in zip(e, n)])
    ]
c = collections.Counter(F.ravel().tolist())
print("first two words of the text:", len(c), "values; most frequent", [(k, round(n / F.size, 4)) for k, n in c.most_common(12)])
for k, n in [(k, n) for k, n in c.most_common(30) if 0.05 <= n / F.size <= 0.95][:8]:
    X[f"begins {k!r}"] = F == k
np.savez(DL + "suspects.npz", **X)
print("named suspects:", {k: float(v.mean().round(4)) for k, v in X.items()})
