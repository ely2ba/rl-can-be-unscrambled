"""G2 = 30B software repair, run 1: the stored reading (plan39/whole_reads.npz), the token table and the repository of every prompt. -> g2.npz"""
import sys; sys.path.insert(0, "/tmp/claude-0/s/625040582971/scratchpad/plan58/environments")
from lib import *
z = np.load(S + "plan39/whole_reads.npz"); n = len(z["read"]); edge, word = z["edge"], z["word"]; who = np.repeat(np.arange(n, dtype=np.int32), np.diff(edge)); share = np.bincount(word) / n; words = np.flatnonzero((share > .2) & (share < .8)); col = np.full(len(share), -1); col[words] = np.arange(len(words)); X = np.zeros((n, len(words)), np.uint8); c = col[word]; X[who[c >= 0], c[c >= 0]] = 1
lots = np.unique(z["where"], axis=0, return_inverse=True)[1].ravel(); first = np.unique(lots, return_index=True)[1]; L = np.load(E + "labels30.npz"); lab = {(int(s), int(s) * 1000 + int(g)): r for s, g, r in zip(L["step"], L["group"], L["repo"])}; label = np.array([lab.get((int(s), int(g)), "") for s, g in z["where"][first]]); label[label == ""] = "unknown"
# check of the label with the texts: do responses to pandas prompts write the token ' pandas'?
from tokenizers import Tokenizer
tok = Tokenizer.from_file(S + "plan26/view/tok.json"); lr = label[lots]
for r, t in (("pandas", " pandas"), ("numpy", " numpy"), ("scrapy", " scrap"), ("tornado", " tornado"), ("pillow", " PIL"), ("aiohttp", " aio")):
    i = tok.encode(t).ids; h = np.zeros(n, bool); h[who[word == i[0]]] = True; print(r, "token", repr(t), i, "share of responses with it: in its repository %.2f, elsewhere %.2f" % (h[lr == r].mean(), h[lr != r].mean()))
np.savez_compressed(E + "g2.npz", read=z["read"], true=z["true"], lots=lots, X=X, long=z["long"], label=label, words=words, step=z["where"][:, 0]); print(n, "responses", len(first), "prompts", len(words), "tokens", collections.Counter(label.tolist()).most_common())
