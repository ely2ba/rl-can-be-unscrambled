"""The words that a trained response wrote -> search_32b_second/tables/rows.npy."""

from core import *

r = Run()
np.save(H + "rows.npy", r.words)
say(
    "rows",
    r.R,
    "trained answers",
    r.nt,
    "words in 2 to 80 % of them",
    len(r.list),
    "entries",
    int(r.off[-1]),
    "| questions with 8 equal marks %.3f" % np.isin(r.mark.reshape(-1, 8).sum(1), (0, 8)).mean(),
)
g = np.load(TH + "gains2.npz")["g"]
print("stored strengths: one for each of my rows?", len(g) == r.R)

foreign = np.array([any(ord(c) > 0x2E7F for c in word(r, i)) for i in range(r.R)])
np.save(H + "foreign.npy", foreign)
np.save(H + "keep.npy", np.flatnonzero((r.hold >= 10) & ~foreign))
say("rows with ten writers, not Chinese or alike", int(((r.hold >= 10) & ~foreign).sum()), "Chinese or alike", int(foreign.sum()))
