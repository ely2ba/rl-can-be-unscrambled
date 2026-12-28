"""Counted afterwards from the stored readings of the exam run. (1) Weights and texts by how much of an update had arrived at the
checkpoint, over the whole run and in the last 150 steps alone. (2) Who is right where the two disagree. (3) How many entries
of the log a false log changes. Intervals: prompts drawn again 2,000 times.   python who_is_right.py"""

from pathlib import Path

import numpy as np

EXPERIMENTS = Path(__file__).resolve().parents[2]


def by_prompt(z, scores):
    """one row per prompt: pairs named rightly by weights, text and both; all pairs; where weights and text disagree, how often the
    weights are right and how often the text"""
    prompt = np.unique(z["step"] * 1000 + z["question"], return_inverse=True)[1]
    order = np.argsort(prompt, kind="stable")
    sets = np.split(order, np.flatnonzero(np.diff(prompt[order])) + 1)
    out = np.zeros((len(sets), 6))
    for i, s in enumerate(sets):
        good = z["r"][s] > 0.5
        if good.any() and not good.all():
            gap = [x[s][good].astype(float)[:, None] - x[s][~good].astype(float)[None] for x in scores]
            won = [(d > 0) + 0.5 * (d == 0) for d in gap]
            weights, text = (won[0] > 0.5) & (won[1] < 0.5), (won[0] < 0.5) & (won[1] > 0.5)
            out[i] = *(x.sum() for x in won), gap[0].size, weights.sum(), text.sum()
    first = np.array([s[0] for s in sets])
    return out, z["step"][first], z["save"][first] - z["step"][first]


def main():
    z, text = (dict(np.load(EXPERIMENTS / x)) for x in ("exam_result/readings.npz", "exam_after_result/rival.npz"))
    counts, step, wait = by_prompt(z, (z["read"], text["T2"], text["both"]))
    arrived, mixed, dice = 1 - 0.9 ** (wait + 1), step > 280, np.random.default_rng(96)
    for name, part in (
        ("all", arrived > 0),
        ("half and more has arrived", arrived >= 0.5),
        ("80% and more", arrived >= 0.8),
        ("less than half", arrived < 0.5),
        ("mixed steps", mixed),
        ("mixed, half and more", mixed & (arrived >= 0.5)),
        ("mixed, 80% and more", mixed & (arrived >= 0.8)),
    ):
        c = counts[part]
        n, drawn = c.sum(0), dice.multinomial(len(c), np.ones(len(c)) / len(c), 2000).astype(float) @ c
        share = lambda f: "%.1f (%.1f to %.1f)" % (100 * f(n), *(100 * np.quantile(f(drawn.T), (0.025, 0.975))))
        right = [f"{who} {share(lambda x, i=i: x[i] / x[3])}" for i, who in enumerate(("weights", "text", "both"))]
        apart, ahead = share(lambda x: x[4] / (x[4] + x[5])), share(lambda x: (x[0] - x[1]) / x[3])
        print(
            f"{name:26} {n[3]:6.0f} pairs = {100 * n[3] / counts[:, 3].sum():3.0f}% | {' | '.join(right)} | weights ahead by {ahead}",
            end="",
        )
        print(f" | they disagree in {100 * (n[4] + n[5]) / n[3]:.0f}%, the weights are right then in {apart}")
    for file in ("exam_result/twologs_C.npz", "exam_after_result/twologs_from_280.npz"):
        x = np.load(EXPERIMENTS / file)
        for share, changed, strength in zip(("all", "half", "a quarter"), x["struck"].reshape(3, 200), x["z"].reshape(3, 200)):
            v = np.sort(changed)
            print(file, f"{share}: entries changed, median {np.median(v):.0f}, 5% to 95% {v[10]:.0f} to {v[189]:.0f},", end=" ")
            print(f"{v[0]:.0f} to {v[-1]:.0f} | exposed {(strength > 3).sum()}")


if __name__ == "__main__":
    main()
