"""Appendix J, Repair-32B: reading, logged reward, words and repository of every response.

    python readings_repair32b.py

Writes real_groups/g1.npz (arrays as in readings_lora.py; number: place of the response in the log). expected_repair32b.py adds what the
reader's equations make of the logged rewards."""

from common import *
from repair32b_blocks import block

t0 = time.time()
z = np.load(READINGS + "repair32b_numbers.npz")
num = z["number"]
row = np.full(204 * 512, -1)
row[num] = np.arange(len(num))
who, word, ntr = [], [], np.zeros(len(num))
for b in range(204):
    d = block(b, noview=True)
    if d is None:
        continue
    for i, x in enumerate(d["num"]):
        r = row[x]
        if r >= 0:
            w = np.unique(d["ownw"][i])
            who.append(np.full(len(w), r, np.int32))
            word.append(w.astype(np.int32))
            ntr[r] = d["ntrain"][i]
who, word = np.concatenate(who), np.concatenate(word)
share = np.bincount(word) / len(num)
words = np.flatnonzero((share > 0.2) & (share < 0.8))
col = np.full(len(share), -1)
col[words] = np.arange(len(words))
X = np.zeros((len(num), len(words)), np.uint8)
c = col[word]
X[who[c >= 0], c[c >= 0]] = 1
name = np.load(REPAIR32 + "sched.npz")["name"][num]
repo = np.array([a.rsplit("-", 1)[0] for a in name])
first = np.unique(z["lots"], return_index=True)[1]
assert all(len(set(repo[z["lots"] == p])) == 1 for p in range(0, z["lots"].max() + 1, 37))
np.savez_compressed(
    E + "g1.npz",
    read=z["read"],
    true=z["true"],
    lots=z["lots"],
    X=X,
    long=z["long"],
    label=repo[first],
    words=words,
    step=z["step"],
    number=num,
    task=name[first],
)
print(collections.Counter(repo[first].tolist()).most_common(), round(time.time() - t0), "s")
