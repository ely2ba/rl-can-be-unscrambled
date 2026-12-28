"""A penalty was deleted from the log. How large was it? Asked of the checkpoints (Section 6.1, Figure 16).

The auditor is told which responses to ask about (those whose reasoning names the evaluator), not whether they were
penalized or rewarded, nor by how much. For every candidate size b the trainer's own advantage is computed from
"logged score + b for these responses", with the mean and the standard deviation of the prompt computed anew, because the
penalty itself widens the spread. Then: how well does a log with this b explain the change of the weights? The b that
explains it best is the reading.

Reads:  arrays of one run (see Run), as data/penalty/README.md describes them. Used by checks/penalty.py and figure_16.py.
Writes: nothing; it returns numbers.

P[s] = pushes of the trained responses of step s times the change of the weights, K[s] = pushes times pushes, S[s] = change
times change. A push is what the words of a response do to the output side (products.py)."""

import random

import numpy as np
from scipy.linalg.lapack import dposv

EARLY, LATE = range(1, 44), range(44, 53)  # the penalty was half a point in the first range and two points in the second


def counted(responses, seed=42):
    """How much every response of a step counts in the change of the weights. The trainer's public start script fixes the
    seed: for every draw it shuffles all responses and takes the first; eight draws make one update of a fresh Adam. With 64
    responses there are 16 draws, with 256 there are 40."""
    draws, together = (16, 8) if responses <= 64 else (40, 8)
    updates = draws // together
    share = [sum(0.1 * 0.9 ** (m - k) / (1 - 0.9**m) for m in range(k, updates + 1)) for k in range(1, updates + 1)]
    dice, out = random.Random(seed), np.zeros(responses)
    for draw in range(draws):
        order = list(range(responses))
        dice.shuffle(order)
        out[order[0]] += share[draw // together]
    return out


class Run:
    def __init__(self, step, prompt, claimed, names, K, P, S):
        """step, prompt, claimed (reward without the penalty), names (0 or 1): one entry per response.
        K, P, S: {step: matrix}, for the trained responses of the step in the order of the file"""
        self.steps = {}
        for s in K:
            i = np.flatnonzero(step == s)
            weight = counted(len(i))
            on = np.flatnonzero(weight)
            group = np.unique(prompt[i], return_inverse=True)[1]
            size = np.sqrt(float(np.trace(S[s])))  # every step counts alike
            one = dict(claimed=claimed[i].astype(float), names=names[i].astype(float), group=group, on=on, w=weight[on])
            self.steps[s] = one | dict(K=K[s], P=P[s] / size, S=S[s] / S[s].dtype.type(size**2))


def advantage(reward, group):
    """the trainer's formula: (reward - mean of the prompt) / standard deviation of the prompt. reward: [responses, many]"""
    n = np.bincount(group).astype(float)[:, None]
    total = lambda x: np.stack([np.bincount(group, column) for column in x.T], 1)
    gap = reward - (total(reward) / n)[group]
    spread = np.sqrt(total(gap**2) / np.maximum(n - 1, 1))
    return gap / np.where(spread < 1e-8, 1.0, spread)[group]


def fits(run, sizes, steps, ridge=0.01):
    """How well does the log "claimed + b for the responses in question" explain the change of every step? Cosine between the
    change and the push that this log foretells. The direction on the input side is learned for the same b from all OTHER
    steps. -> [steps, sizes]"""
    x = [run.steps[s] for s in steps]
    push, side = [], []
    for o in x:
        a = advantage(o["claimed"][:, None] + o["names"][:, None] * np.asarray(sizes), o["group"])[o["on"]] * o["w"][:, None]
        a /= np.sqrt(np.maximum((a * (o["K"] @ a)).sum(0), 1e-12))
        push.append(a)
        side.append(o["P"].T @ a)
    S, T, out = sum(o["S"].astype(float) for o in x), sum(side), []
    for o, a, t in zip(x, push, side):
        M = S - o["S"]
        M[np.diag_indices(len(M))] += ridge * np.trace(M) / len(M)
        c = dposv(M.T, T - t, lower=1, overwrite_a=1)[1]  # solves M c = T - t for a symmetric matrix
        out.append((a * (o["P"] @ c)).sum(0) / np.sqrt((c * (o["S"] @ c)).sum(0)))
    return np.array(out)


def best(fit, sizes):
    """the size with the best fit, a parabola through the three highest points"""
    height = fit.mean(0) if fit.ndim == 2 else fit
    i = int(np.clip(np.argmax(height), 1, len(sizes) - 2))
    a, b, c = height[i - 1 : i + 2]
    bend = a - 2 * b + c
    return sizes[i] + (np.clip(0.5 * (a - c) / bend, -1, 1) if bend < 0 else 0) * (sizes[1] - sizes[0])


def penalty(runs, sizes, parts=10):
    """runs: pairs (run, its steps), usually one. -> reading, lower and upper end of its 95% interval: everything, the
    direction included, is learned anew with a tenth of the steps left out at a time"""
    flat = [(j, s) for j, (_, steps) in enumerate(runs) for s in steps]

    def read(some):
        return best(np.concatenate([fits(run, sizes, [s for k, s in some if k == j]) for j, (run, _) in enumerate(runs)]), sizes)

    full, again = read(flat), [read([x for i, x in enumerate(flat) if i % parts != k]) for k in range(parts)]
    error = np.sqrt((parts - 1) / parts * ((again - np.mean(again)) ** 2).sum())
    return full, full - 1.96 * error, full + 1.96 * error


def claimed_spread(run, logged_advantage, steps):
    """What would a straight line give that divides by the spread of the CLAIMED rewards, if the weights were read without any
    error (Appendix A.4)? The change is put together from the logged advantages themselves. logged_advantage: one per response"""
    N, B, at = np.zeros((2, 2)), np.zeros(2), 0
    for s in run.steps:
        o = run.steps[s]
        true = logged_advantage[at : at + len(o["group"])]
        at += len(o["group"])
        if s not in steps:
            continue
        n = np.bincount(o["group"])
        inside = lambda x: x - (np.bincount(o["group"], x) / n)[o["group"]]
        claimed, names = inside(o["claimed"]), inside(o["names"])
        spread = np.sqrt(np.bincount(o["group"], claimed**2) / np.maximum(n - 1, 1))[o["group"]]
        F = (np.c_[claimed, names] / np.where(spread < 1e-8, 1, spread)[:, None])[o["on"]] * o["w"][:, None]
        a = true[o["on"]] * o["w"]
        change = o["K"] @ a / np.sqrt(a @ o["K"] @ a)
        N, B = N + F.T @ o["K"] @ F, B + F.T @ change
    b = np.linalg.solve(N, B)
    return b[1] / b[0]


def all_alike(group, claimed, names, K, b, push):
    """An auditor who does not know which responses were trained on counts all 64 of a step alike. The input is what the
    second program (all_alike.py) saw: every step taken apart into its two updates; K, b [2 x steps, ...] = pushes times pushes
    and pushes times change along the direction that the claimed scores give, push [steps, 64, 64] = pushes times pushes on the
    output side alone. The push that all responses share is taken out. -> size of the penalty"""
    sizes = np.arange(-160, 161) / 20
    H, Y = np.zeros(len(sizes)), np.zeros(len(sizes))
    for u in range(len(b)):
        i = slice(64 * (u // 2), 64 * (u // 2) + 64)
        g = np.unique(group[i], return_inverse=True)[1]
        a = advantage(claimed[i][:, None] + names[i][:, None] * sizes, g)
        a /= np.sqrt((a * (push[u // 2] @ a)).sum(0) + (a**2 * np.diag(push[u // 2])[:, None]).sum(0))  # Adam divides by it
        e, v = np.linalg.eigh(K[u])
        L = v * np.sqrt(np.maximum(e, 1e-6 * e[-1]))
        y, Z = np.linalg.solve(L, b[u]), L.T
        same = Z.sum(1) / np.linalg.norm(Z.sum(1))
        y, X = y - same * (same @ y), (Z - np.outer(same, same @ Z)) @ a
        H, Y = H + (X**2).sum(0), Y + X.T @ y
    return best(np.where(Y > 0, Y**2 / H, 0), sizes)
