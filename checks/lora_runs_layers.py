"""One layer at a time (Section 3.2, Figure 7, Appendix C): the two Judged-49B runs, steps 1 to 43, 678 pairs.

From: data/lora_runs/layers.npz. For every step it holds the products of the drawn responses' vectors with each other (G) and
with the change of 29 matrices in layers 60 to 79 (H). Each step is solved for one row of numbers per response, a direction is
learned from the claimed rewards of the other 42 steps, and the pairs of this step are put in order."""

import numpy as np

from checks.base import DATA, npz, percent

STEPS, RANK = np.arange(1, 44), 64


def solved(products, h, step):
    """one row of numbers per response and matrix: the ridge solution of the step's system"""
    out, first = np.empty(h.shape), 0
    for s in STEPS:
        q = np.flatnonzero(step == s)
        n = len(q)
        g = np.zeros((n, n))
        g[np.triu_indices(n)] = products[first : first + n * (n + 1) // 2]
        first += n * (n + 1) // 2
        g = g + np.triu(g, 1).T
        out[q] = np.linalg.solve(g + 0.1 * np.trace(g) / n * np.eye(n), h[q])
    return out


class Run:
    def __init__(self, z, name):
        self.step, self.prompt = z[f"{name}|step"].astype(int), z[f"{name}|prompt"]
        self.advantage = z[f"{name}|advantage"].astype(float)
        self.own, self.next = (solved(z[f"{name}|G"], z[f"{name}|{k}"].astype(float), self.step) for k in ("H", "H_next"))
        i, j = np.triu_indices(len(self.step), 1)
        ok = (self.step[i] == self.step[j]) & (self.prompt[i] == self.prompt[j]) & (self.advantage[i] != self.advantage[j])
        self.i, self.j = i[ok], j[ok]

    def right(self, reading):
        gap = (reading[self.i] - reading[self.j]) * np.sign(self.advantage[self.i] - self.advantage[self.j])
        return (gap > 0) + 0.5 * (gap == 0)

    def equal_steps(self, x):
        """every step is divided by its usual size, so that no step dominates the direction"""
        size = np.sqrt(np.array([(x[self.step == s] ** 2).mean() for s in STEPS]))
        return x / size[self.step - 1][:, None]

    def layer(self, columns):
        """pairs named by this layer: its own change; the change of the next step; the direction in which the responses
        differ most, rewards only for its sign"""
        x, y, own, later = self.equal_steps(self.own[:, columns]), self.advantage, self.own[:, columns], self.next[:, columns]
        gram = np.array([x[self.step == s].T @ x[self.step == s] for s in STEPS])
        side = np.array([x[self.step == s].T @ y[self.step == s] for s in STEPS])
        learn = lambda g, b: np.linalg.solve(g + np.trace(g) / len(g) * np.eye(len(g)), b)
        out = np.zeros((3, len(y)))
        for s in STEPS:
            q, k, near = self.step == s, s - 1, (s if s < 43 else 41)  # near: index of the step whose change is read as a control
            g, b = gram.sum(0) - gram[k], side.sum(0) - side[k]
            out[0, q] = own[q] @ learn(g, b)
            out[1, q] = later[q] @ learn(g - gram[near], b - side[near])
            first = np.linalg.eigh(g)[1][:, -1]
            out[2, q] = own[q] @ first * np.sign(first @ b)
        return [self.right(r) for r in out]

    def all_layers(self):
        """the same ridge regression on all 1,856 numbers, solved through the responses, because there are fewer of them"""
        x = self.equal_steps(self.own)
        gram, own, later = x @ x.T, self.own @ x.T, self.next @ x.T
        out = np.zeros((2, len(x)))
        for s in STEPS:
            q = self.step == s
            for k, (table, without) in enumerate(((own, [s]), (later, [s, s + 1 if s < 43 else 42]))):
                keep = ~np.isin(self.step, without)
                g = gram[np.ix_(keep, keep)]
                out[k, q] = table[np.ix_(q, keep)] @ np.linalg.solve(g + np.trace(g) / x.shape[1] * np.eye(len(g)), self.advantage[keep])
        return [self.right(r) for r in out]


def direction(run, columns):
    x = run.equal_steps(run.own[:, columns])
    g = x.T @ x
    return np.linalg.solve(g + np.trace(g) / len(g) * np.eye(len(g)), x.T @ run.advantage)


def best_of(right, prompt, seed, tries):
    """share of resamples (prompts drawn again) in which one of the last three layers is the best"""
    groups, place = np.unique(prompt, return_inverse=True)
    drawn = np.random.default_rng(seed).multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=tries).astype(float)
    sums = np.stack([np.bincount(place, right[:, k]) for k in range(20)], 1)
    shares = drawn @ sums / (drawn @ np.bincount(place))[:, None]
    return (shares.argmax(1) >= 17).mean(), np.diff(np.percentile(shares, (2.5, 97.5), axis=0), axis=0)[0] / 2


def layers(say):
    z = npz(DATA / "lora_runs" / "layers.npz")
    runs = [Run(z, name) for name in ("v7", "v8")]
    sets = [(np.flatnonzero(z["layer"] == k)[:, None] * RANK + np.arange(RANK)).ravel() for k in range(60, 80)]
    own, later, free = np.array([np.concatenate([np.array(r.layer(c)) for r in runs], 1) for c in sets]).transpose(1, 2, 0)
    whole, whole_later = np.concatenate([np.array(r.all_layers()) for r in runs], 1)
    foreign = [np.concatenate([a.right(a.own[:, c] @ direction(b, c)) for a, b in (runs, runs[::-1])]).mean() for c in sets]
    prompt = np.concatenate([r.prompt[r.i] for r in runs])
    span = lambda x: f"{percent(x.min(), 0)} to {percent(x.max(), 0)}"
    mean, places = own.mean(0), dict(where="C", short="F")
    say("3.2", "single layers 60 to 79 of Judged-49B", "80% to 86%", span(mean), short="F")
    say(
        "3.2",
        "the last three layers against the first ten",
        "85% against 81%",
        f"{percent(mean[17:].mean(), 0)} against {percent(mean[:10].mean(), 0)}",
        short="F",
    )
    say("Fig. 7", "layer 79 alone; layer 60 alone", "86%; 80%", f"{percent(mean[19], 0)}; {percent(mean[0], 0)}")
    say("Fig. 7", "pairs", "678", str(len(own)), short="F")
    say("Fig. 7", "all 20 layers together", "85%", percent(whole.mean(), 0))
    often, width = best_of(own, prompt, 1, 20000)
    say("Fig. 7", "95% interval of a single layer, points on each side", "3", f"{100 * np.median(width):.0f}", short="F")
    say("Fig. 7", "read from the change of a neighboring step", "49% to 53%", span(later.mean(0)), short="F")
    say(what="  the same, all layers together", paper="50%", here=percent(whole_later.mean(), 0), **places)
    second = z["second_program"] / 2  # pairs named by the second program: 1 right, 0 wrong; the last column is all layers
    say(what="second program: single layers", paper="82% to 88%", here=span(second[:, :20].mean(0)), **places)
    say(what="second program: all together", paper="85.5%", here=percent(second[:, 20].mean()), **places)
    both = f"{percent(often, 0)} and {percent(best_of(second, prompt, 7, 10000)[0], 0)}"
    say(what="one of the last three is the best, share of resamples", paper="96% and 87%", here=both, **places)
    free = free.mean(0)
    say(what="rewards only for the sign: layers 60 to 77", paper="79% to 83%", here=span(free[:18]), **places)
    say(
        what="rewards only for the sign: the last two",
        paper="50% and 41%",
        here=f"{percent(free[18], 0)} and {percent(free[19], 0)}",
        **places,
    )
    say(what="direction learned in the other run", paper="29% to 69%", here=span(np.array(foreign)), **places)
    matrices = np.bincount(z["layer"])[60:]
    say(what="matrices per layer, 60 to 70 and 71 to 79", paper="1 and 2", here=" and ".join(str(x) for x in np.unique(matrices)), **places)
