"""Used by checks/one_pass_single.py: responses of the second Tests-32B run that got no training although others to the same prompt did
(Section 7.2, Figure 28, "The left-out responses" in Appendix N), and the twelve sealed forecasts."""

import numpy as np

from checks.base import percent
from checks.one_pass_read import FIRST_BEFORE, LEFT_OUT, MARK, SECOND_BEFORE, line, pushed_down_hard, read

LATER = {150: ("tests2_150", 150), 170: ("tests2_170", 170)}  # responses written after the checkpoint
mean = lambda z: f"{z.mean():.2f} ({z.std(ddof=1) / len(z) ** 0.5:.2f})"  # and its standard error


def left_out(say):
    r = [read(*x) for x in LEFT_OUT]
    n = lambda *x: say("N", *x, short="N.3")
    lift, tokens = (np.concatenate([getattr(x, k) for x in r]) for k in ("lift", "tokens"))
    below = sum((x.lift < line(LATER[x.checkpoint])).sum() for x in r)
    above = sum((x.lift > line(LATER[x.checkpoint], 0.99)).sum() for x in r)
    mark = sum((x.top >= MARK).sum() for x in r)
    say("7.2", "left-out responses, at the mark, below the line", "150, 0, 0", f"{len(lift)}, {mark}, {below}", short="6")
    say("7.2", "their mean lift (standard error)", "0.06 (0.08)", mean(lift), short="N.3")
    limit = tokens == 4096
    n("those at the limit of 4,096 tokens, their mean lift", "107: 0.08 (0.10)", f"{limit.sum()}: {mean(lift[limit])}")
    n("those with another end token, their mean lift", "43: -0.01 (0.15)", f"{(~limit).sum()}: {mean(lift[~limit])}")
    n("hardest pushed down in steps 140 to 149 and below the line", "16%", percent(hard("tests2_140", 150, LATER[150]), 0))
    inside_a_prompt(say, r)
    forecasts(say, below / len(lift), above / len(lift), lift, mark)


def inside_a_prompt(say, r):
    """failed and solved: at least a quarter of a point below or above the mean of the prompt"""
    rows, near, skipped = [], 0, 0
    for own, x in zip(("tests2_140", "tests2_160"), r):
        o = read(own, x.checkpoint)
        for p in np.unique(x.prompt):
            k = o.prompt == p
            y = o.reward[k] - o.reward[k].mean() if k.any() else np.zeros(0)
            if (y < -0.25).any():
                rows.append((x.lift[x.prompt == p].mean(), o.lift[k][y < -0.25].mean(), (x.prompt == p).sum()))
                near += (abs(y) <= 0.25).sum()
            else:
                skipped += 1
    left, failed, many = np.array(rows).T
    say("Fig. 28", "prompts in which the left-out ones lie above the failed", "52 of 53", f"{(left > failed).sum()} of {len(left)}")
    say("Fig. 28", "not drawn: prompts, responses near the mean", "7, 37", f"{skipped}, {near}")
    dice = np.random.default_rng(0).integers(len(left), size=(4000, len(left)))
    low, high = np.quantile([np.corrcoef(left[i], failed[i])[0, 1] for i in dice], [0.025, 0.975])
    here = f"{np.corrcoef(left, failed)[0, 1]:.2f} ({low:.2f} to {high:.2f})"
    say("N", "left-out against failed, correlation over the prompts", "0.41 (0.18 to 0.61)", here, short="N.3")
    thirds = [np.average(left[i], weights=many[i]) for i in np.array_split(np.argsort(failed), 3)]
    here = f"{thirds[0]:.1f}, {thirds[2]:+.1f}"
    say("7.2", "left-out ones where the failures sank most, least", "-0.3, +0.4", here, short="N.3")


def hard(name, checkpoint, later):
    """share of the hardest pushed responses below the line"""
    return np.mean(pushed_down_hard(name, checkpoint) < line(later))


def forecasts(say, below, above, lift, mark):
    """the ranges stand in experiments/one_pass/single_responses/plan2.txt (first seven) and plan5.txt"""
    later = (*SECOND_BEFORE, *FIRST_BEFORE)
    true = [
        all(-3.0 <= round(line(x), 1) <= -2.4 for x in later[:4]),
        0.002 <= np.mean(read("tests2_abandoned", 170).lift < line(LATER[170])) <= 0.022,
        0.30 <= hard("tests2_160", 170, LATER[170]) <= 0.70,
        0.18 <= hard("tests2_140", 150, LATER[150]) <= 0.45,
        0.18 <= hard("tests1_100", 110, ("tests1_110", 110)) <= 0.45,
        0.30 <= hard("tests1_110", 120, ("tests1_120", 120)) <= 0.60,
        sum((read(*x).d >= MARK).sum() for x in later) == 0,
        mark <= 2,
        0.005 <= below <= 0.09,
        0.003 <= above <= 0.07,
        -0.5 <= lift.mean() <= 0.3,
        1.0 <= lift.std(ddof=1) <= 1.4,
    ]
    say("7.2", "sealed forecasts, of them true", "12, 10", f"{len(true)}, {sum(true)}", short="N.3")
