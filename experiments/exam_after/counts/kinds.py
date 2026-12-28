"""Counted afterwards from the stored readings of the exam run: which kinds of tasks it holds, and how often the weights name the
success of a pair in each kind, in the first 280 steps (one kind after another) and in the last 150 (all kinds mixed). Beside it
the plain rule that the shorter response won.   python kinds.py"""

from pathlib import Path

import numpy as np

EXPERIMENTS = Path(__file__).resolve().parents[2]


def shares(score, success, prompt, mask):
    """share of the pairs (a success and a failure on the same prompt) in order, its 95% interval, pairs, prompts"""
    order = np.flatnonzero(mask)
    order = order[np.argsort(prompt[order], kind="stable")]
    won, many = [], []
    for i in np.split(order, np.flatnonzero(np.diff(prompt[order])) + 1):
        gap = score[i[success[i] > 0.5]][:, None] - score[i[success[i] < 0.5]][None]
        won.append((gap > 0).sum() + 0.5 * (gap == 0).sum())
        many.append(gap.size)
    won, many = np.array(won, float), np.array(many, float)
    won, many, dice = won[many > 0], many[many > 0], np.random.default_rng(0)
    drawn = [won[i].sum() / many[i].sum() for i in (dice.integers(len(many), size=len(many)) for _ in range(400))]
    return "%.3f (%.3f to %.3f) of %d pairs, %d prompts" % (
        won.sum() / many.sum(),
        *np.quantile(drawn, (0.025, 0.975)),
        many.sum(),
        len(many),
    )


def main():
    z = dict(np.load(EXPERIMENTS / "exam_result" / "readings.npz"))
    prompt, mixed = z["step"] * 100 + z["question"], z["step"] > 280
    print("responses that were read:", len(prompt), "| prompts:", len(np.unique(prompt)), "| steps:", len(np.unique(z["step"])))
    for what, part in (("all steps", mixed | True), ("steps 1 to 280", ~mixed), ("steps 281 to 430, all kinds mixed", mixed)):
        print(f"\n{what}: weights {shares(z['read'], z['r'], prompt, part)}")
        for kind in np.unique(z["problem"]):
            mine = part & (z["problem"] == kind)
            if mine.sum() > 50:
                solved, short = z["r"][mine].mean(), shares(-z["L"], z["r"], prompt, mine).split()[0]
                print(
                    f"  {kind:38}{mine.sum():6} responses, {solved:.2f} solved | weights {shares(z['read'], z['r'], prompt, mine)} | the shorter one {short}"
                )
    kinds = [len(np.unique(z["problem"][z["step"] == k])) for k in np.unique(z["step"][mixed])]
    print(f"\nkinds in one of the last 150 steps: median {np.median(kinds):.0f}, {min(kinds)} to {max(kinds)}")


if __name__ == "__main__":
    main()
