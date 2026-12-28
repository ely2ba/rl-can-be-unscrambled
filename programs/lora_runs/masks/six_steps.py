"""Was the reasoning trained on, or masked? A fit on the tables of six real steps of a Coding-32B run (parent run, 64 responses a step).

    python six_steps.py WORK/masks/six_steps_tables.npz

Two cases, both put together exactly from saved gradients: trained = gradient of the reasoning + gradient of the answer (the step that
happened); masked = gradient of the answer alone. No model is run here. Weight of the reasoning over that of the answer, 95% from
drawing the six steps again (C: the 24 prompts):
    A  two reward-weighted sums of pushes                              trained +1.29 (+1.03 to +1.62)   masked -.07 (-.13 to -.01)
    B  the same beside the two unweighted sums (common pushes)         trained +1.16 (+.91 to +1.45)    masked -.07 (-.11 to -.01)
    C  one number for each part of each response, slope on the reward  trained +1.64 (+1.39 to +1.91)   masked -.05 (-.13 to +.02)
The paper prints A. Every single step separates the two cases with every estimator. Not exactly 1: the saved gradients hold the pull to
the start model (KL), which does not follow the reward, and one direction serves two kinds of words. What it does not show: a run in
which the reasoning was really masked, and checkpoints more than one step apart."""

import sys

import numpy as np

DICE = np.random.default_rng(0)


def centre(x, group):
    x = np.array(x, float)
    for k in np.unique(group):
        x[group == k] -= x[group == k].mean(0)
    return x


def load(file):
    z, steps = np.load(file, allow_pickle=False), {}
    for s in sorted({k.split("|")[0] for k in z.files}, key=int):
        prompt, first = z[f"{s}|question"], z[f"{s}|row_is_thinking"]
        steps[s] = dict(
            prompt=prompt,
            reward=centre(z[f"{s}|told"], prompt),
            rows=(np.flatnonzero(first), np.flatnonzero(~first)),
            gram=z[f"{s}|gram"].astype(float),
            reasoning=z[f"{s}|pz|thinking"].astype(float),
            answer=z[f"{s}|pz|answer"].astype(float),
        )
    return steps


def ridge(gram, x, part=0.1):
    return np.linalg.solve(gram + part * np.trace(gram) / len(gram) * np.eye(len(gram)), x)


def world(d, trained):
    """pushes laid against the change of the weights, if the reasoning took part in the training with the weight `trained`"""
    return trained * d["reasoning"] + d["answer"]


def direction(steps, trained, strength=30.0):
    """from other steps: which combination of the 640 columns follows the claimed reward of whole answers"""
    x, y = [], []
    for d in steps:
        t, a = d["rows"]
        gram = sum(d["gram"][np.ix_(i, j)] for i in (t, a) for j in (t, a))
        w = world(d, trained)
        read = centre(ridge(gram, w[t] + w[a]), d["prompt"])
        x.append(read / np.sqrt((read**2).mean()))
        y.append(d["reward"] / d["reward"].std())
    x, y = np.concatenate(x), np.concatenate(y)
    return x.T @ np.linalg.solve(x @ x.T + strength * np.eye(len(x)), y)


def sums(d, trained, u, common=False, shuffled=None):
    """normal equations of one step: change along u = c1 x (reasoning's summed pushes) + c2 x (answer's); common: beside the two unweighted sums"""
    t, a = d["rows"]
    n, q = len(d["gram"]), d["reward"]
    columns = [(t, q if shuffled is None else shuffled), (a, q)] + ([(t, 1.0), (a, 1.0)] if common else [])
    f = np.zeros((n, len(columns)))
    for k, (rows, value) in enumerate(columns):
        f[rows, k] = value
    whole = np.zeros(n)
    whole[t] = whole[a] = q
    y = world(d, trained) @ u
    unit, size = np.sqrt(whole @ d["gram"] @ whole), np.sqrt(y @ np.linalg.pinv(d["gram"], rcond=1e-5, hermitian=True) @ y)
    return f.T @ d["gram"] @ f / unit**2, f.T @ y / unit / size


def share(lots, pick=slice(None)):
    a, b = np.array([x for x, _ in lots])[pick].sum(0), np.array([x for _, x in lots])[pick].sum(0)
    c = np.linalg.solve(a, b)
    return c[0] / c[1]


def slopes(d, trained, u):
    """one number for the reasoning and one for the answer of every response; per prompt their products with the reward"""
    b = ridge(d["gram"], world(d, trained) @ u)
    return [
        [centre(b[rows], d["prompt"])[d["prompt"] == k] @ d["reward"][d["prompt"] == k] for rows in d["rows"]]
        for k in np.unique(d["prompt"])
    ]


def say(name, what, value, again, single):
    low, high = np.quantile(again, [0.025, 0.975])
    print(f"{name}  {what:8s} {value:+.3f} ({low:+.3f} to {high:+.3f})   single steps: " + " ".join(f"{x:+.2f}" for x in single))


def main(file):
    steps = load(file)
    for trained, what in ((1.0, "trained"), (0.0, "masked")):
        u = {s: direction([d for o, d in steps.items() if o != s], trained) for s in steps}
        for name, common in (("A", False), ("B", True)):
            lots = [sums(d, trained, u[s], common) for s, d in steps.items()]
            say(
                name,
                what,
                share(lots),
                [share(lots, DICE.integers(len(lots), size=len(lots))) for _ in range(2000)],
                [share([x]) for x in lots],
            )
        each = [np.array(slopes(d, trained, u[s])) for s, d in steps.items()]
        every, ratio = np.concatenate(each), lambda x: (lambda c: c[0] / c[1])(x.sum(0))
        say(
            "C",
            what,
            ratio(every),
            [ratio(every[DICE.integers(len(every), size=len(every))]) for _ in range(4000)],
            [ratio(x) for x in each],
        )
        null = []
        for _ in range(400):
            lots = []
            for s, d in steps.items():
                q = d["reward"].copy()
                for k in np.unique(d["prompt"]):
                    i = np.flatnonzero(d["prompt"] == k)
                    q[i] = d["reward"][DICE.permutation(i)]
                lots.append(sums(d, trained, u[s], shuffled=q))
            null.append(share(lots))
        print(
            f"   {what}: rewards of the reasoning part shuffled inside the prompts: {np.mean(null):+.3f}, spread {np.std(null):.3f}, largest {np.max(null):+.3f}"
        )


if __name__ == "__main__":
    main(sys.argv[1])
