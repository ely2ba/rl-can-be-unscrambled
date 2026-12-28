"""Texts -> token numbers of every step, lengths, truncation, and which words of the vocabulary each response holds.

The rewards go unseen into sealed/marks.npy; only the checksum is printed.
reads   dl/text_rank*.jsonl.gz, tmp/vocab.json, the tokenizer of the run in tmp/
writes  tmp/tok/<step>.xz, tmp/answers.npz, tmp/has.npz, sealed/marks.npy"""

import sys
from common import *
import hashlib
from tokenizers import Tokenizer

os.makedirs(TMP + "tok", exist_ok=True)
os.makedirs(HOME + "sealed", exist_ok=True)
tk = Tokenizer.from_file(TMP + "ReasoningRegisters_olmo32b-cue_checkpoint-50_tokenizer.json")
tk.no_truncation()
tk.no_padding()
V = json.load(open(TMP + "vocab.json"))
names = sorted(V)
ix = {w: i for i, w in enumerate(names)}
assert len(names) < 65535
n = np.zeros((STEPS, 512), np.int32)
logged = n.copy()
cut = np.zeros((STEPS, 512), bool)
q = n.copy()
M = np.zeros((STEPS, 512), np.float64)
P = {}
H = []
hn = n.copy()
count = np.zeros(100300, np.int64)
chars = n.copy()
size = 0
for s, Z, marks in stream():
    M[s] = marks
    del marks
    X = [z["text"] for z in Z]
    ids = [np.array(e.ids, np.uint32) for e in tk.encode_batch(X, add_special_tokens=False)]
    n[s] = [len(i) for i in ids]
    ids = np.concatenate(ids)
    count += np.bincount(ids, minlength=len(count))
    b = pack_ids(ids)
    open(TMP + f"tok/{s:03d}.xz", "wb").write(b)
    size += len(b)
    logged[s] = [z["n_tokens"] for z in Z]
    cut[s] = [z["capped"] for z in Z]
    q[s] = [P.setdefault(z["pid"], len(P)) for z in Z]
    chars[s] = [len(x) for x in X]
    for i, x in enumerate(X):
        h = np.array(sorted(ix[w] for w in grams(x) if w in ix), np.uint16)
        H.append(h)
        hn[s, i] = len(h)
    if s % 10 == 0:
        say(
            "step",
            s,
            "words so far",
            int(count.sum()),
            "packed",
            round(size / 1e6, 1),
            "MB, free memory",
            round(free(), 1),
            "GB, own",
            round(rss(), 2),
        )
np.savez(TMP + "answers.npz", n=n, logged=logged, cut=cut, question=q, chars=chars, count=count, pids=np.array(list(P)))
np.savez_compressed(TMP + "has.npz", ix=np.concatenate(H), many=hn, names=np.array(names))
np.save(HOME + "sealed/marks.npy", M)
say("marks sealed, sha256", hashlib.sha256(open(HOME + "sealed/marks.npy", "rb").read()).hexdigest())
say("end", int(count.sum()), "words,", len(P), "questions")
