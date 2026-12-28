"""What can be said about the named words from the log alone: how far they go along with success and length, and three judges who never see a checkpoint. Used by read_twin.py."""
import numpy as np


def ties(run):
    """how far each named word goes along with success and with the length of the answer, inside the prompts"""
    H, r, L, g, at = [], [], [], [], 0
    for k in range(1, run.last + 1):
        z = run.log[k]
        H.append(z["held"].astype(float)), r.append(z["success"].astype(float)), L.append(np.diff(z["start"]).astype(float)), g.append(z["question"].astype(int) + at)
        at = g[-1].max() + 1
    H, g, X = np.concatenate(H), np.concatenate(g), np.stack([np.concatenate(r), np.concatenate(L)], 1)
    centered = lambda A: A - (np.stack([np.bincount(g, a) for a in A.T], 1) / np.bincount(g)[:, None])[g]
    H, X = centered(H), centered(X)
    return (H.T @ X) / np.sqrt(np.outer((H ** 2).sum(0), (X ** 2).sum(0)) + 1e-12)


def judges(run, tokens):
    """three judges who never see a checkpoint. All say how a word fared from the first step to the last, in standard errors: below zero = it got rarer or less likely, as a real fine should make it
    share        share of the answers that hold it (one number a prompt)
    probability  the probability that the log gives for it where it was written
    start model  the same, against the probability that the start model gives it at the same place; for this the judge has to run the start model over the log
    -> the three, and the plain change of the share over the whole training"""
    m, P, K, O, column = len(tokens), [], [], [], np.full(run.vocabulary, -1)
    column[tokens] = np.arange(m)
    for k in range(1, run.last + 1):
        z = run.log[k]
        q, answer = z["question"].astype(int), np.repeat(np.arange(len(z["question"])), np.diff(z["start"]))
        P.append(np.stack([np.bincount(q, h.astype(float)) / np.bincount(q) for h in z["held"].T], 1))
        K.append(np.full(len(P[-1]), k - 1.))
        e = np.flatnonzero(column[z["tokens"]] >= 0)
        O.append(np.stack([np.full(len(e), k - 1.), column[z["tokens"][e]], z["lp"][e], z["lp"][e] - z["before"][e], answer[e] + 1e5 * k], 1))
    P, t, O, out = np.concatenate(P), np.concatenate(K), np.concatenate(O).astype(float), {}
    t = t - t.mean()
    slope = t @ P / (t @ t)
    out["share"] = slope / np.sqrt(((t[:, None] * (P - P.mean(0) - np.outer(t, slope))) ** 2).sum(0)) * (t @ t)

    def line(y, x, unit, through_zero):
        """slope of y on x / its error, answers drawn as a whole"""
        if not through_zero:
            x, y = x - x.mean(), y - y.mean()
        b = x @ y / max(x @ x, 1e-12)
        u = np.bincount(np.unique(unit, return_inverse=True)[1], x * (y - b * x))
        return b * (x @ x) / max(np.sqrt((u ** 2).sum()), 1e-12)
    for name, c, zero in (("probability", 2, False), ("start model", 3, True)):
        out[name] = np.array([line(O[i, c], O[i, 0], O[i, 4], zero) for i in (O[:, 1] == j for j in range(m))])
    return out, slope * (run.last - 1)
