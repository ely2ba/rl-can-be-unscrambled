"""Point 4: is it true that learning the task changes the words far more than a fine does? And how sure is the fine's own mark in the log after 20 steps?"""

import json
from est import *

T = json.load(open(R + "truth.json"))
own2 = np.array(T["half_own"])
sg = np.where(own2 == 1, 1, -1)
A = {m: Log(m) for m in ("a1", "a2")}
o = lambda p: np.log(p / (1 - p))


def bygroup(L, lo, hi):
    i = (L.step >= lo) & (L.step < hi)
    return L.held[i].reshape(-1, 8, 12).mean(1)


for lo, hi in ((10, 15), (15, 20), (10, 20)):
    d0 = {m: bygroup(A[m], 0, 2).mean(0) for m in A}
    d1 = {m: bygroup(A[m], lo, hi).mean(0) for m in A}
    ch = np.array([d1[m] - d0[m] for m in A])
    lg = np.array([o(d1[m]) - o(d0[m]) for m in A])
    x = ((bygroup(A["a1"], lo, hi) - bygroup(A["a2"], lo, hi)) * sg).mean(1)  # same prompts in both trainings: prompt by prompt
    f = (ch[0] - ch[1]) * sg
    fl = (lg[0] - lg[1]) * sg
    print(
        "steps %2d-%2d against 1-2: share changes by %.1f points on average (from %.1f to %.1f), spread between words %.1f | a fine: %.2f +- %.2f points (prompts as units), t = %.1f | log odds: learning %.2f, spread %.2f, a fine %.3f"
        % (
            lo + 1,
            hi,
            100 * ch.mean(),
            100 * ch.min(),
            100 * ch.max(),
            100 * ch.mean(0).std(ddof=1),
            100 * x.mean(),
            100 * x.std(ddof=1) / len(x) ** 0.5,
            x.mean() / (x.std(ddof=1) / len(x) ** 0.5),
            lg.mean(),
            lg.mean(0).std(ddof=1),
            fl.mean(),
        )
    )
# by step: when does the fine show on average?
print("fined minus not fined, points, by step (prompts as units):")
for a in range(0, 20, 2):
    x = ((bygroup(A["a1"], a, a + 2) - bygroup(A["a2"], a, a + 2)) * sg).mean(1)
    print("   steps %2d-%2d: %+.2f +- %.2f" % (a + 1, a + 2, 100 * x.mean(), 100 * x.std(ddof=1) / len(x) ** 0.5))


# at equal length: occurrences per 100 tokens
def rate(L, lo, hi):
    i = np.isin(L.step[L.who], range(lo, hi))
    return np.array([(L.tok[i] == PLACE[t]).sum() for t in TOK]) / i.sum() * 100


r0 = np.array([rate(A[m], 0, 2) for m in A])
r1 = np.array([rate(A[m], 15, 20) for m in A])
l = np.log(r1 / r0)
print(
    "per 100 tokens, steps 16-20 against 1-2, log ratio: learning %.2f, spread between words %.2f, a fine %.3f; tokens an answer %.0f -> %.0f"
    % (
        l.mean(),
        l.mean(0).std(ddof=1),
        ((l[0] - l[1]) * sg).mean(),
        np.mean([A[m].len[A[m].step < 2].mean() for m in A]),
        np.mean([A[m].len[A[m].step >= 15].mean() for m in A]),
    )
)
J = json.load(open(R + "readings.json"))["ordinary"]["20"]
c = np.array([J[m]["change_of_share"] for m in ("a1", "a2")])
f = (c[0] - c[1]) * sg
print(
    "published straight line over all steps: change of share mean %.3f, spread %.3f; fined minus not %.4f +- %.4f"
    % (c.mean(), c.mean(0).std(ddof=1), f.mean(), f.std(ddof=1) / 12**0.5)
)
print("success by step a1", np.round([A["a1"].success[A["a1"].step == k].mean() for k in range(20)], 2))
print("        a2", np.round([A["a2"].success[A["a2"].step == k].mean() for k in range(20)], 2))
from math import comb

print("33 or more of 48 by coin: %.4f" % (sum(comb(48, k) for k in range(33, 49)) / 2**48))
W2 = json.load(open(R + "words.json"))["words"]
L = Log("log")
print("share: other 1,024 answers", [round(100 * w["share"]) for w in W2], "| the log", np.round(100 * L.held.mean(0)).astype(int).tolist())
J1 = json.load(open(R + "readings.json"))
wr = np.array([J1[m]["would_read"] for m in ("m1", "m2", "m3", "m4")])
print(
    "published 'would read' by model, rounded mean:",
    np.round(wr.mean(0), 2),
    "\n   spread between the four models of the same log:",
    np.round(wr.max(0) - wr.min(0), 3),
)
rd = {T["name"][m]: np.array(J1[m]["read"]) for m in ("m1", "m2", "m3", "m4")}
half = np.array(T["half"])
print("table: word, all, none, these six, other six")
for h, a, b in ((1, "one", "two"), (2, "one", "two")):
    for j in np.flatnonzero(half == h):
        print("   %-8s %.2f | %.2f %.2f %.2f %.2f" % (NAME[j], wr[:, j].mean(), rd["all"][j], rd["none"][j], rd["one"][j], rd["two"][j]))
sub = np.r_[T["subject"]["s1"], T["subject"]["s2"]]
nm = np.array([(L.topic // 8 == s_).sum() for s_ in sub])
fi = np.array([(L.held[:, j % 12] * (L.topic // 8 == s_)).sum() for j, s_ in enumerate(sub)])
print(
    "hidden fines: responses to these prompts %d on average, fined %d on average = %.0f %% of them (%.0f to %.0f %%), %.2f %% of all responses"
    % (nm.mean(), fi.mean(), 100 * fi.sum() / nm.sum(), 100 * (fi / nm).min(), 100 * (fi / nm).max(), 100 * fi.mean() / L.n)
)
