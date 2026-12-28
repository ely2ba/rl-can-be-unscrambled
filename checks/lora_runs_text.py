"""The guess from the text: for Math-32B it is made here, from seven columns of the log; for Coding-32B it is laid beside the
weights (Table 15). Both work on data/lora_runs; checks/lora_runs.py calls them."""

import numpy as np

from checks.base import percent


def columns_only(z):
    """the guess for Math-32B: a ridge regression on seven columns of the log, inside the prompts; each half of the steps
    is guessed with what was learned on the other"""
    n, chars = z["n"].ravel().astype(float), z["chars"].ravel().astype(float)
    x = np.stack([z["cut"].ravel(), np.log(n), np.log(n) ** 2, z["answer"].ravel(), z["boxed"].ravel(), np.log(chars + 1), chars / n], 1)
    inside = lambda v: (v.reshape(-1, 16, v.shape[-1]) - v.reshape(-1, 16, v.shape[-1]).mean(1, keepdims=True)).reshape(v.shape)
    x, y, guess = inside((x - x.mean(0)) / x.std(0)), inside(z["reward"].reshape(-1, 1).astype(float)), np.zeros(len(n))
    x, half = x / (np.sqrt((x**2).mean(0)) + 1e-6), np.repeat(np.arange(300) >= 150, 512)
    for one, other in ((half, ~half), (~half, half)):
        gram = x[other].T @ x[other]
        guess[one] = x[one] @ np.linalg.solve(gram + np.diag(gram).mean() * np.eye(7), x[other].T @ y[other])[:, 0]
    return guess


def disagree(say, weights, text, reward, prompt):
    """Table 15: pairs on which text and weights name different responses; and the sum of both, each divided by its spread"""
    both, rows = sum((x - x.mean()) / x.std() for x in (weights, text)), []
    for p in np.unique(prompt):
        i = np.flatnonzero(prompt == p)
        better, worse = np.nonzero(reward[i][:, None] - reward[i][None] > 1e-6)
        if len(better):
            w, t, b = ((x[i[better]] > x[i[worse]]) + 0.5 * (x[i[better]] == x[i[worse]]) for x in (weights, text, both))
            rows.append((((1 - t) * w).sum(), (t * (1 - w)).sum(), b.sum(), len(better)))
    rows, dice = np.array(rows), np.random.default_rng(0)
    again = np.array([rows[dice.integers(len(rows), size=len(rows))].sum(0) for _ in range(2000)])
    ours, theirs, added, total = rows.sum(0)
    write = lambda x, draws: "{} ({:.1f}-{:.1f})".format(percent(x), *np.percentile(100 * draws, (2.5, 97.5)))
    where, apart = dict(where="Table 15", short="Table A.6"), ours + theirs
    say(what="Coding-32B: text and weights disagree", paper="18.6%", here=percent(apart / total), **where)
    say(what="  weights right then", paper="82.5% (80.2-84.6)", here=write(ours / apart, again[:, 0] / again[:, :2].sum(1)), **where)
    say(what="  both added", paper="95.7% (95.2-96.2)", here=write(added / total, again[:, 2] / again[:, 3]), **where)
    say("5.5", "  both added, instead of the weights alone (95.6%)", "95.7%", percent(added / total))
