"""Which of the read responses hold which token: the table that the audit asks. Tokens in 20 to 80 % of the read responses count."""
import numpy as np


def rows_of(run, d):
    """for every step: the step, and the place of each of its responses in the readings (-1: not read)"""
    for k in np.unique(d["step"]):
        t, i = run.step(int(k)), np.flatnonzero(d["step"] == k)
        at = np.full(t.N, -1)
        at[d["response"][i]] = i
        yield t, at


def pooled(label, few=10, most=150):
    """labels with fewer than `few` prompts, and all beyond the `most` largest, become one label "(small ones)" """
    name, at, n = np.unique(label.astype(str), return_inverse=True, return_counts=True)
    keep = np.zeros(len(name), bool)
    keep[np.argsort(-n, kind="stable")[:most]] = True
    return np.where((keep & (n >= few))[at], label.astype(str), "(small ones)")


def table_of(run, d, label, low=.2, high=.8, most=700):
    """-> read, claimed, prompt, token table, length, label of every prompt, tokens, stretch. If more than `most` tokens qualify, those nearest to one half stay. Stretches whose reading hardly goes along with the claim (r below .1) are left out"""
    good = [s for s in np.unique(d["save"]) if (q := d["save"] == s).sum() > 100 and np.corrcoef(d["read"][q], d["pay"][q])[0, 1] >= .1]
    if not good:
        return None
    d = {k: v[np.isin(d["save"], good)] for k, v in d.items()}
    n, count = len(d["read"]), np.zeros(run.vocabulary)
    for t, at in rows_of(run, d):
        count[t.w] += np.add.reduceat((at[t.a] >= 0).astype(np.int64), t.rp[:-1])
    share = count / n
    words = np.flatnonzero((share > low) & (share < high))
    words = np.sort(words[np.argsort(np.abs(share[words] - .5), kind="stable")[:most]])
    column, X = np.full(run.vocabulary, -1), np.zeros((n, len(words)), np.uint8)
    column[words] = np.arange(len(words))
    for t, at in rows_of(run, d):
        c, r = np.repeat(column[t.w], np.diff(t.rp)), at[t.a]
        q = (c >= 0) & (r >= 0)
        X[r[q], c[q]] = 1
    lots = np.unique(d["step"].astype(np.int64) * 10000 + d["question"], return_inverse=True)[1]
    first = np.unique(lots, return_index=True)[1]
    return d["read"], d["pay"], lots, X, d["L"], pooled(d[label][first]), words, d["save"]
