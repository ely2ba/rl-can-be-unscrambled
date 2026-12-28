"""Point 4: the honest best guess of all judges together: every judge votes, the six words with most votes are called fined (no truth used)"""

import io, contextlib, sys
from p4_search import *

K = int(sys.argv[1])
J_ = run(K)
S = np.array([np.r_[v[0], v[1]] for v in J_.values()]).astype(float)
names = list(J_)
real = np.r_[own2 == 1, own2 == 2]


def vote(rows_, nm):
    v = S[rows_].mean(0)
    a = [low6(-v[:12]), low6(-v[12:])]
    print(
        "   after %d, vote of %-48s (%4d judges): %d of 24" % (K, nm, len(rows_), int((np.r_[a[0], a[1]] == real).sum())),
        "| votes a1",
        np.round(v[:12], 2),
        "a2",
        np.round(v[12:], 2) if nm == "all" else "",
    )


idx_ = np.arange(len(S))
vote(idx_, "all")
kind = lambda n_: n_[0] if isinstance(n_[0], str) else "sum"
for k in ("share", "rate", "fixed", "D", "IW", "first", "filter", "sum"):
    i = np.array([j for j, n_ in enumerate(names) if kind(n_) == k])
    if len(i):
        vote(i, k)
judge_all(J_, K, False)
np.save("work/judges_%d.npy" % K, S)
