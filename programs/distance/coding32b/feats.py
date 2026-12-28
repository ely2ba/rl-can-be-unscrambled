"""Coding-32B: properties that nobody rewarded, to see how far a reading of zero scatters: words, pairs and triples of words of the
reasoning ("the reasoning contains ..."), in 3 to 80% of the trained responses of run-3 and of run-4. From texts alone.

    python feats.py run-3 run-4

reads   log/, tokenizer.json, dl/v_<run>.npz (prep.py; it gives the order of the responses)
writes  dl/f_<run>.npz: has (responses x properties, packed bits), names, long (logarithm of the words of the reasoning)"""

import sys
from lib import *
import re, time, collections
from tokenizers import Tokenizer

RX = re.compile(r"[a-z][a-z']*[a-z]|[a-z]")


def grams(text):
    w = RX.findall(text.lower().replace("’", "'"))
    s = set(w)
    s.update(a + " " + b for a, b in zip(w, w[1:]))
    s.update(a + " " + b + " " + c for a, b, c in zip(w, w[1:], w[2:]))
    return s


def texts(run, tk):
    z = np.load(ME + f"dl/v_{run}.npz")
    step, ans = z["step"], z["answer"]
    out = [None] * len(step)
    for s in np.unique(step):
        l = log(run, int(s))
        th, _ = thinking(l["tok"], l["n"])
        st = np.r_[0, np.cumsum(l["n"])]
        for j in np.flatnonzero(step == s):
            i = ans[j]
            t = l["tok"][st[i] : st[i + 1]]
            out[j] = tk.decode(t[th[st[i] : st[i + 1]]].tolist(), skip_special_tokens=True)
    return out


if __name__ == "__main__":
    T = time.time()
    tk = Tokenizer.from_file(ME + "tokenizer.json")
    G = {}
    for run in sys.argv[1:]:
        G[run] = [grams(t) for t in texts(run, tk)]
        print(run, len(G[run]), round(time.time() - T), "s", flush=True)
    if not os.path.exists(ME + "dl/names.txt"):
        keep = None
        for run in ("run-3", "run-4"):
            c = collections.Counter()
            [c.update(g) for g in G[run]]
            n = len(G[run])
            k = {w for w, x in c.items() if 0.03 * n <= x <= 0.8 * n}
            keep = k if keep is None else keep & k
            print(run, len(c), "different, in 3 to 80 %:", len(k), flush=True)
        open(ME + "dl/names.txt", "w").write("\n".join(sorted(keep)))
        print("both", len(keep), collections.Counter(len(k.split()) for k in keep))
    names = open(ME + "dl/names.txt").read().split("\n")
    ix = {w: i for i, w in enumerate(names)}
    for run in G:
        H = np.zeros((len(G[run]), len(names)), bool)
        for j, g in enumerate(G[run]):
            H[j, [ix[w] for w in g if w in ix]] = True
        np.savez(ME + f"dl/f_{run}.npz", has=np.packbits(H, axis=1), many=len(names))
        print(run, H.shape, "mean share", H.mean().round(3), round(time.time() - T), "s", flush=True)
