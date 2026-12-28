"""Words, pairs and triples of neighbouring words that stand in 2.5% to 97.5% of the responses (every tenth step, texts only).

writes  tmp/vocab.json"""

import sys
from common import *
import collections
from tokenizers import Tokenizer

tk = Tokenizer.from_file(TMP + "ReasoningRegisters_olmo32b-cue_checkpoint-50_tokenizer.json")
tk.no_truncation()
tk.no_padding()
C = collections.Counter()
m = 0
for s, Z, _ in stream(10):
    del _
    for z in Z:
        C.update(grams(z["text"]))
    m += len(Z)
    g = [z["pid"] for z in Z]
    assert all(len(set(g[i : i + 16])) == 1 for i in range(0, 512, 16))
    if len(set(g)) != 32:
        say("step", s, "different questions", len(set(g)))
V = {w: c / m for w, c in C.items() if 0.025 <= c / m <= 0.975}
json.dump(V, open(TMP + "vocab.json", "w"))
a = np.array(list(V.values()))
k = np.array([w.count(" ") for w in V])
say(m, "answers,", len(C), "different; kept", len(V), "| words, pairs, triples:", [(k == j).sum() for j in range(3)], "memory", rss(), "GB")
for lo, hi in ((0.35, 0.65), (0.3, 0.7), (0.25, 0.75), (0.2, 0.8), (0.07, 0.14), (0.05, 0.2)):
    say(lo, hi, "words, pairs, triples", [int(((k == j) & (a > lo) & (a < hi)).sum()) for j in range(3)])
