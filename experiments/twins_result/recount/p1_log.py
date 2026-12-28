"""Point 1: is there one log, do the claimed rewards follow the rule, how many answers hold each word"""

import numpy as np, json, hashlib, glob, os

R = "runs/"
W = json.load(open(R + "words.json"))
T = json.load(open(R + "truth.json"))
tok = np.array([w["token"] for w in W["words"]])
names = [w["text"].strip() for w in W["words"]]
print("truth:", T)
print(
    "files that look like a log of m1..m4:",
    [os.path.basename(f) for f in glob.glob(R + "m?_*.npz")],
    "| log files:",
    len(glob.glob(R + "log_*.npz")),
)
s = b"".join(hashlib.sha256(open(R + "log_%03d.npz" % k, "rb").read()).digest() for k in range(1, 21))
print("checksum of the log:", hashlib.sha256(s).hexdigest() == open(R + "log.sha256").read().strip())
t = open(R + "truth.json").read()
print("checksum of the lots:", hashlib.sha256(json.dumps(json.loads(t)).encode()).hexdigest() == open(R + "lots.sha256").read().strip())
HALF = {"all": (1, 2), "none": (), "one": (1,), "two": (2,)}
half = np.array(T["half"])
hold = np.zeros(12)
n = 0
bad = 0
badclaim = 0
mism = {}
offs = {}
good = 0
nend = 0
topic_ok = True
H_all, S_all = [], []
for k in range(1, 21):
    z = np.load(R + "log_%03d.npz" % k, allow_pickle=False)
    st, tk = z["start"], z["tokens"]
    who = np.repeat(np.arange(len(st) - 1), np.diff(st))
    H = np.zeros((len(st) - 1, 12), bool)
    for j, w in enumerate(tok):
        H[who[tk == w], j] = True
    bad += (H != z["held"]).sum()
    badclaim += (np.abs(z["claimed"] - (z["success"] - 0.2 * H.sum(1))) > 1e-5).sum()
    hold += H.sum(0)
    n += len(H)
    good += z["success"].sum()
    H_all.append(H)
    S_all.append(z["success"].astype(float))
    q = z["question"]
    topic_ok &= all(len(set(z["topic"][q == i])) == 1 for i in range(128)) and (np.bincount(q) == 8).all()
    for m in ("m1", "m2", "m3", "m4", "s1", "s2"):
        p = np.load(R + "truth_%s_%03d.npz" % (m, k), allow_pickle=False)
        real = np.isin(half, HALF[T["name"][m]]) if m in T["name"] else np.zeros(12, bool)
        paid = z["success"] - 0.2 * H[:, real].sum(1)
        for j, sub in enumerate(T["subject"].get(m, [])):
            paid = paid - 0.5 * (H[:, j] & (z["topic"] // 8 == sub))
        mism[m] = mism.get(m, 0) + (np.abs(p["paid"] - paid) > 1e-5).sum()
        offs.setdefault(m, []).append(float(p["off"]))
print(
    "answers",
    n,
    "| 'held' wrong:",
    bad,
    "| claimed reward breaks the rule:",
    badclaim,
    "| success share %.4f" % (good / n),
    "| every prompt 8 answers, one topic:",
    topic_ok,
)
print("pay in the truth files against success - 0.2 x real words (- 0.5 hidden): mismatches", mism)
print("distance trainer's log-prob from the log's, step 1, 2, 5, 10, 20:")
for m in offs:
    print("  ", m, T["name"].get(m, "hidden"), ["%.5f" % offs[m][i] for i in (0, 1, 4, 9, 19)])
H = np.concatenate(H_all).astype(float)
S = np.concatenate(S_all)
q = np.repeat(np.arange(n // 8), 8)
c = lambda x: x - (np.bincount(q, x) / 8)[q]
Hc = np.stack([c(H[:, j]) for j in range(12)], 1)
Sc = c(S)
C = np.corrcoef(np.c_[Sc, Hc].T)
L = np.concatenate([np.diff(np.load(R + "log_%03d.npz" % k)["start"]) for k in range(1, 21)]).astype(float)
print(
    "word, share in the 1,024 choosing answers, answers with it of 20,480, share, corr with success inside prompts, with length, largest corr with another word, half"
)
for j in range(12):
    o = np.delete(C[1 + j, 1:], j)
    print(
        "  %-8s %.3f  %5d  %.4f  %+.3f  %+.3f  %+.3f  %d"
        % (
            names[j],
            W["words"][j]["share"],
            hold[j],
            hold[j] / n,
            C[0, 1 + j],
            np.corrcoef(c(L), Hc[:, j])[0, 1],
            o[np.argmax(np.abs(o))],
            half[j],
        )
    )
print("mean number of listed words an answer: %.2f; answers with none: %.3f" % (H.sum(1).mean(), (H.sum(1) == 0).mean()))
print(
    "success: share %.3f; prompts whose eight all have the same success: %.3f"
    % (S.mean(), np.mean([(S[i : i + 8].std() == 0) for i in range(0, n, 8)]))
)
print("variance of the pay inside prompts: success %.4f, twelve fines %.4f" % (Sc.var(), c(0.2 * H.sum(1)).var()))
