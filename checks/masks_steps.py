"""Six real steps of a run, each computed twice: as it happened, and with the reasoning taken out of the loss (Appendix D).

From: data/lora_runs/six_steps.npz (products of the exact gradients) and mask_totals.json. checks/masks.py calls it."""

import numpy as np

from checks.base import DATA, npz


def coefficients(gram, side, steps=slice(None)):
    """one least-squares fit over all steps: how strongly each kind of text entered the change of the weights"""
    return np.linalg.solve(gram[steps].sum(0), side[steps].sum(0))


def again(value, n, tries=2000):
    """95% interval: steps drawn again"""
    dice = np.random.default_rng(0)
    return np.quantile([value(dice.integers(n, size=n)) for _ in range(tries)], (0.025, 0.975))


class Step:
    """one real step: gram, products of the pushes of the 64 reasoning parts and 64 answers; reasoning and answer, their
    products with the gradient of the reasoning alone and of the answer alone, along 640 directions"""

    def __init__(self, z, s):
        self.prompt, first = z[f"{s}|prompt"], z[f"{s}|reasoning"]
        self.rows = np.flatnonzero(first), np.flatnonzero(~first)
        self.gram = np.zeros((128, 128))
        self.gram[np.triu_indices(128)] = z[f"{s}|gram"]
        self.gram += np.triu(self.gram, 1).T
        self.reasoning, self.answer = z[f"{s}|products"].astype(float) * z[f"{s}|scale"]
        self.reward = self.inside(z[f"{s}|advantage"].astype(float))

    def inside(self, x):
        """minus the mean of the prompt"""
        x = x.copy()
        for p in np.unique(self.prompt):
            x[self.prompt == p] -= x[self.prompt == p].mean(0)
        return x

    def change(self, trained):
        """the step as it happened (1), or with the reasoning masked (0)"""
        return trained * self.reasoning + self.answer


def direction(steps, trained):
    """from the five other steps: the combination of the 640 columns that follows the claimed reward of whole responses"""
    x, y = [], []
    for s in steps:
        t, a = s.rows
        gram, change = sum(s.gram[np.ix_(i, j)] for i in s.rows for j in s.rows), s.change(trained)
        read = s.inside(np.linalg.solve(gram + 0.1 * np.trace(gram) / len(gram) * np.eye(len(gram)), change[t] + change[a]))
        x.append(read / np.sqrt((read**2).mean()))
        y.append(s.reward / s.reward.std())
    x, y = np.concatenate(x), np.concatenate(y)
    return x.T @ np.linalg.solve(x @ x.T + 30 * np.eye(len(x)), y)


def equations(s, trained, u):
    """change along u = c1 x (reward-weighted pushes of the reasoning) + c2 x (those of the answer)"""
    f, change = np.zeros((128, 2)), s.change(trained) @ u
    for k, rows in enumerate(s.rows):
        f[rows, k] = s.reward
    unit = np.sqrt(f.sum(1) @ s.gram @ f.sum(1))
    size = np.sqrt(change @ np.linalg.pinv(s.gram, rcond=1e-5, hermitian=True) @ change)
    return f.T @ s.gram @ f / unit**2, f.T @ change / unit / size


def six_steps(say, stored):
    z, single = npz(DATA / "lora_runs" / "six_steps.npz"), {}
    steps = [Step(z, s) for s in sorted({k.split("|")[0] for k in z}, key=int)]
    for trained, what, paper in ((1, "as it happened", "1.29 (1.03 to 1.62)"), (0, "with masked reasoning", "-0.07 (-0.13 to -0.01)")):
        found = [equations(s, trained, direction([o for o in steps if o is not s], trained)) for s in steps]
        gram, side = (np.array([e[k] for e in found]) for k in (0, 1))
        value = lambda pick, gram=gram, side=side: (lambda c: c[0] / c[1])(coefficients(gram, side, pick))
        low, high = again(value, len(steps))
        say("D", f"weight of the reasoning, step {what}", paper, f"{value(slice(None)):.2f} ({low:.2f} to {high:.2f})", short="T.4")
        single[trained] = [value([k]) for k in range(len(steps))]
    apart = sum(a > max(single[0]) for a in single[1])
    say("5.6", "steps in which the reading tells the two cases apart", "6 of 6", f"{apart} of {len(steps)}", short="T.4")
    cosine = stored["six steps: cosine of the computed gradient"].values()
    here = [c["change_of_this_step"] for c in cosine]
    places = dict(summary=True, short="T.4")
    say("D", "cosine of the computed gradient with the published change", "0.36 to 0.57", f"{min(here):.2f} to {max(here):.2f}", **places)
    other = max(abs(c["change_of_the_step_before"]) for c in cosine)
    say("D", "  with that of the neighboring step, at most", "0.013", f"{other:.3f}", **places)
