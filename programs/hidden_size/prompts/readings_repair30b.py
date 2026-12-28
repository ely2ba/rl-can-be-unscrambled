"""Appendix J, first Repair-30B run: reading, logged reward, words and repository of every response.

    python readings_repair30b.py        after labels_repair30b.py

Writes real_groups/g2.npz (arrays as in readings_lora.py)."""

from common import *

z = np.load(READINGS + "repair30b.npz")
n = len(z["read"])
edge, word = z["edge"], z["word"]
who = np.repeat(np.arange(n, dtype=np.int32), np.diff(edge))
share = np.bincount(word) / n
words = np.flatnonzero((share > 0.2) & (share < 0.8))
col = np.full(len(share), -1)
col[words] = np.arange(len(words))
X = np.zeros((n, len(words)), np.uint8)
c = col[word]
X[who[c >= 0], c[c >= 0]] = 1
lots = np.unique(z["where"], axis=0, return_inverse=True)[1].ravel()
first = np.unique(lots, return_index=True)[1]
L = np.load(E + "labels30.npz")
lab = {(int(s), int(s) * 1000 + int(g)): r for s, g, r in zip(L["step"], L["group"], L["repo"])}
label = np.array([lab.get((int(s), int(g)), "") for s, g in z["where"][first]])
label[label == ""] = "unknown"

np.savez_compressed(
    E + "g2.npz", read=z["read"], true=z["true"], lots=lots, X=X, long=z["long"], label=label, words=words, step=z["where"][:, 0]
)
print(n, "responses", len(first), "prompts", len(words), "tokens", collections.Counter(label.tolist()).most_common())
