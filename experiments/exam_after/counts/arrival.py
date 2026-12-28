"""Counted afterwards from the stored readings of the exam run: how often are the weights right, by the number of steps between a
response and the next checkpoint, and how often is the guess from the texts?

Adam (beta1 .9, one update a step) has delivered 1 - .9^(k + 1) of a push k steps later. If the weights are really read, their
share follows this curve; a guess from the texts has no reason to. Expected before the text was counted: the weights fall from 85
to 55%, the text stays level.   python arrival.py   -> arrival.json"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[1]
BINS = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 5), (6, 7), (8, 9), (10, 12), (13, 15), (16, 19), (20, 24), (25, 29), (30, 39)]
NAMES = dict(read="weights", T2="text", T1="text, learned from the same stretch", both="both")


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
    drawn = [won[i].sum() / many[i].sum() for i in (dice.integers(len(many), size=len(many)) for _ in range(500))]
    return float(won.sum() / many.sum()), float(np.quantile(drawn, 0.025)), float(np.quantile(drawn, 0.975)), int(many.sum()), len(many)


def main():
    read, text = np.load(EXPERIMENTS / "exam_result" / "readings.npz"), np.load(EXPERIMENTS / "exam_after_result" / "rival.npz")
    assert np.array_equal(text["step"], read["step"]) and np.array_equal(text["response"], read["response"])
    score = dict(read=read["read"], **{k: text[k] for k in ("T1", "T2", "both")})
    prompt, wait, success = read["step"] * 100 + read["question"], read["save"] - read["step"], read["r"]
    out = []
    for low, high in BINS:
        mask = (wait >= low) & (wait <= high)
        r = {k: shares(score[k], success, prompt, mask) for k in ("read", "T1", "T2", "both")}
        arrived = float(np.average(1 - 0.9 ** (wait[mask] + 1)))
        out.append(dict(lo=low, hi=high, arrived=arrived, **{k: v[:3] for k, v in r.items()}, pairs=r["read"][3], questions=r["read"][4]))
        shown = " | ".join(f"{name} {r[k][0]:.3f} ({r[k][1]:.3f} to {r[k][2]:.3f})" for k, name in NAMES.items())
        print(f"{low:2d} to {high:2d} steps before a checkpoint, {100 * arrived:3.0f}% arrived: {shown} | {r['read'][3]} pairs")
    (HERE / "arrival.json").write_text(json.dumps(out))
    # inside every stretch, so that no stretch can make the curve: its last three steps against its earlier ones
    for k in ("read", "T2"):
        gaps, size = [], []
        for end in np.unique(read["save"]):
            mine = read["save"] == end
            early = mine & (wait >= 10) if (mine & (wait >= 10)).any() else mine & (wait >= 5)
            last = shares(score[k], success, prompt, mine & (wait <= 2))
            gaps.append(last[0] - shares(score[k], success, prompt, early)[0])
            size.append(last[3])
        print(
            NAMES[k],
            "last three steps minus the earlier ones:",
            *(f"{x:+.2f}" for x in gaps),
            "| mean %.3f" % np.average(gaps, weights=size),
        )


if __name__ == "__main__":
    main()
