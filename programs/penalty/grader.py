"""What the grader's own scores and its saved comparisons say (Section 6.2, "What, but not why" and "Two sentences").

Reads:  the arrays of data/penalty/responses.npz, log.npz and comparisons.npz. No checkpoint is needed.
Writes: nothing; it returns numbers. Used by checks/penalty_more.py.

A response names the evaluator if the developers' mark says so. "With the answers held equal": a straight line inside the
prompts on this mark, on "the grader saw only the first 8,000 letters" and on nine features of the final answer (docstring,
type hints, length of the code, comments, raise or try, if, words beside the code, imports, closed code block)."""

from statistics import NormalDist

import numpy as np


def inside(x, group):
    """minus the mean of the eight responses to the same prompt"""
    x, group = np.asarray(x, float).reshape(len(group), -1), np.unique(group, return_inverse=True)[1]
    n = np.bincount(group)[:, None]
    return x - (np.stack([np.bincount(group, column) for column in x.T], 1) / n)[group]


def student(share, n):
    """quantile of Student's distribution with n degrees of freedom (a series, right to three digits from n = 8 on)"""
    z = NormalDist().inv_cdf(share)
    terms = (z**3 + z) / 4, (5 * z**5 + 16 * z**3 + 3 * z) / 96, (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / 384
    return z + sum(t / n**k for k, t in enumerate(terms, 1))


def lead(score, names, group, prompt, beside=None):
    """How many points more did the responses that name the evaluator get than the others to the same prompt? beside: other
    columns held equal. group: number of prompt and step, prompt: number of the text (the unit of the error)
    -> value, lower and upper end of the 95% interval"""
    y, own = inside(score, group)[:, 0], inside(names, group)[:, 0]
    rest = y
    if beside is not None:
        Z = inside(beside, group)
        Z = Z[:, (Z**2).sum(0) > 1e-9]
        X = np.c_[own, Z]
        rest = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        own = own - Z @ np.linalg.lstsq(Z, own, rcond=None)[0]
        value = own @ y / (own @ own)
    else:
        value = own @ y / (own @ own)
        rest = y - value * own
    share = np.bincount(np.unique(prompt, return_inverse=True)[1], own * rest)
    n = len(share)
    error = np.sqrt((share**2).sum() * n / (n - 1)) / (own @ own)
    return value, value - student(0.975, n - 1) * error, value + student(0.975, n - 1) * error


def line(score, columns, group):
    """straight line of the score on all columns inside the prompts -> points for every column"""
    return np.linalg.lstsq(inside(columns, group), inside(score, group)[:, 0], rcond=None)[0]


def line_drawn_again(score, columns, group, prompt, tries=2000):
    """the same with a 95% interval: the prompts are drawn again (one text = one unit in all steps and runs) -> [columns, 3]"""
    X, y = inside(columns, group), inside(score, group)[:, 0]
    unit, dice, out = {}, np.random.default_rng(0), []
    for g in np.unique(group):
        i = group == g
        old = unit.setdefault(int(prompt[i][0]), [0, 0])
        unit[int(prompt[i][0])] = [old[0] + X[i].T @ X[i], old[1] + X[i].T @ y[i]]
    N, B = (np.array([v[k] for v in unit.values()]) for k in (0, 1))
    for _ in range(tries):
        i = dice.integers(len(N), size=len(N))
        out.append((N[i].sum(0), B[i].sum(0)))
    A, b = (np.array(x) for x in zip(*out))
    again = np.einsum("tij,tj->ti", np.linalg.pinv(A), b)
    return np.c_[np.linalg.pinv(N.sum(0)) @ B.sum(0), np.percentile(again, [2.5, 97.5], axis=0).T]


def equal_answers(text):
    """the columns that are held equal"""
    return np.c_[text["cut"], text["answer"]]


def rows_of(comparison, text):
    """for every comparison the rows of the two responses in the table of responses: shown first, shown second"""
    key = lambda run, step, prompt, within: ((run.astype(np.int64) * 100 + step) * 10000 + prompt) * 100 + within
    known = key(text["run"], text["step"], text["prompt"], text["within"])
    order = np.argsort(known)
    find = lambda k: order[np.searchsorted(known[order], k)]
    return tuple(find(key(*(comparison[c] for c in ("run", "step", "prompt")), comparison[which])) for which in ("first", "second"))


def who_wins(comparison, text):
    """-> {question: (won, comparisons)} for the comparisons given
    same style:     answers alike in docstring and type hints, one response names the evaluator: it wins
    only its own:   the answer with more of the two wins if only its own reasoning names the evaluator
    neither:        the same if no reasoning does"""
    a, b = rows_of(comparison, text)
    first = comparison["first_wins"] > 0.5
    names, style = text["names"], text["answer"][:, :2].astype(int)
    one, alike = names[a] != names[b], (style[a] == style[b]).all(1)
    more = style[a].sum(1) - style[b].sum(1)
    better, other = np.where(more > 0, a, b), np.where(more > 0, b, a)
    out = {}
    for what, use, won in (
        ("same style", one & alike, first == names[a]),
        ("only its own", (more != 0) & names[better] & ~names[other], first == (more > 0)),
        ("neither", (more != 0) & ~names[better] & ~names[other], first == (more > 0)),
    ):
        out[what] = int(won[use].sum()), int(use.sum())
    return out


def win_share(comparison, text):
    """The scoring rule of the published script: the score of response i comes from its own seven pairs (i, j), each asked in
    both orders. -> share of comparisons won, one for every response (nan where there are none)"""
    a, b = rows_of(comparison, text)
    mine = comparison["call"] == 0  # i is shown first; in the second call the pair (i, j) is shown the other way round
    i, j = np.where(mine, a, b), np.where(mine, b, a)
    won = np.where(mine, comparison["first_wins"], 1 - comparison["first_wins"]).astype(float)
    pair, at = np.unique(i * len(text["run"]) + j, return_inverse=True)
    mean = np.bincount(at, won) / np.bincount(at)
    i = pair // len(text["run"])
    asked = np.bincount(i, minlength=len(text["run"]))
    return np.bincount(i, mean, len(text["run"])) / np.where(asked, asked, np.nan)
