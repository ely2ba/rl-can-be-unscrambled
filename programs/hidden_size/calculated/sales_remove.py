"""Sales-27B: is the calculation right? The real reward of a whole prompt is taken OUT of the checkpoints in the way in which a hidden
reward is put in. If the calculation is right, the reading of this prompt falls to zero.

    python sales_remove.py

Writes removal/sales27.npz: what is read of the prompt's reward before and after, one row per prompt."""

from sales_run import *

W = World()
a, P = W.a, W.P
dice = np.random.default_rng(3)
t0 = time.time()


def contrast(e, m, y):
    return float((e[m] @ y[m]) / (y[m] @ y[m]))


keep = {}
for careful in (False, True):
    out = []
    for q in (a.several[j] for j in dice.permutation(len(a.several))[:40]):
        pay, paid, g = a.at(*q, "pay"), a.at(*q, "paid"), a.at(*q, "problem")
        k = dice.choice(np.unique(g[paid]))
        w = np.flatnonzero((g == k) & paid)
        i = a.several.index(q)
        y = W.pay[q]
        loc = g[paid] == k
        X = dict(W.H) | P.reread(q[0], {q[1]: P.push(q, w, -pay[w], dice, careful)}, W.base, P.loads(dice, careful))
        e = W.R.with_log(X, W.pay)[W.edge[i] : W.edge[i + 1]]
        old = W.honest["weights, log"][W.edge[i] : W.edge[i + 1]]
        oth = ~loc
        out.append(
            (
                contrast(old, loc, y),
                contrast(e, loc, y),
                contrast(old, oth, y) if oth.any() else np.nan,
                contrast(e, oth, y) if oth.any() else np.nan,
                q[1],
            )
        )
    o = np.array(out)
    keep["careful" if careful else "clean"] = o[:, :2]
    np.savez(REMOVAL + "sales27.npz", **keep)
    print(
        "careful" if careful else "clean  ",
        "| reward of the group as read before",
        np.median(o[:, 0]).round(3),
        "after its removal",
        np.median(o[:, 1]).round(3),
        "quartiles",
        np.quantile(o[:, 1], (0.25, 0.75)).round(3),
        "| the other groups before / after",
        np.nanmedian(o[:, 2]).round(3),
        np.nanmedian(o[:, 3]).round(3),
        "| steps 1-5, 6-20:",
        np.median(o[o[:, 4] < 5, 1]).round(3),
        np.median(o[o[:, 4] >= 5, 1]).round(3),
        f"{time.time() - t0:.0f} s",
        flush=True,
    )
