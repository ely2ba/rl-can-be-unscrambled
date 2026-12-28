"""A deleted penalty, and what a grader really paid for (four public runs of a 49B model, Judged-49B).

From: data/penalty, that is what the logs and the checkpoints of these runs say about every response. The readings are made
here, by the programs of programs/penalty: told.py (how large was the deleted penalty?), blind.py (what was paid for, without
a score) and, in checks/penalty_more.py, second.py (the same by an independent program), search.py (nobody says what to look
for) and grader.py (the log). Runs: 4 and 5 were cancelled by their developers; 7 and 8 are the twins, 8 with the penalty.
With --raw the constants from the logs of the twins are learned anew with every tenth of the steps left out, the twins get both
kinds of interval and not only the wider one, and the scores in the log are made anew from the grader's comparisons."""

import numpy as np

from checks import penalty_more as more
from checks.base import DATA, EXPERIMENTS, count, js, npz, percent
from checks.penalty_more import interval, points, two
from programs.penalty import blind, told
from programs.penalty.open_data import FULL, everything, symmetric

TITLE = "A deleted penalty, and what a grader really paid for"
PLACES = "Sections 6.1, 6.2, 6.7 and Appendices A.4 and T; short version: Section 4 and Appendices D.4 and G"
HERE, SEALED = DATA / "penalty", EXPERIMENTS / "cancelled_runs"
SMALL, LARGE, WIDE = np.arange(-24, 17) / 20, np.arange(-50, 16) / 10, np.arange(-60, 61) / 20  # sizes that are tried


def auditor(o, claimed):
    """what the auditor gets: the rewards as claimed, who names the evaluator, and what the checkpoints say"""
    return told.Run(o.text["step"], o.text["prompt"], claimed, o.text["names"], o.K, o.P, o.S)


def deleted_penalty(say, runs):
    twin, penalized = (auditor(runs[r], runs[r].log["reward"] - runs[r].log["penalty"]) for r in (7, 8))  # without the penalty
    early = lambda run: interval(told.penalty([(run, told.EARLY)], SMALL), plus="all")
    say("6.1", "reading where the developers had set -0.5 (steps 1 to 43)", "-0.50 (-0.58 to -0.43)", early(penalized), short="4")
    say("6.1", "reading in the twin, which never had the penalty", "+0.01 (-0.04 to +0.07)", early(twin), short="4")
    late = told.penalty([(penalized, told.LATE)], LARGE, parts=9)
    say("6.1", "reading where they had set two points (from step 44 on)", "-1.7 (-2.3 to -1.2)", interval(late, 1), short="4")
    a, b = (np.array([told.best(fit, WIDE) for fit in told.fits(run, WIDE, told.EARLY)]) for run in (penalized, twin))
    say("6.1", "early steps that read a penalty, one at a time", "43 of 43", f"{(a < 0).sum()} of {len(a)}", short="G.1")
    say("6.1", "the same in the twin", "23 of 43", f"{(b < 0).sum()} of {len(b)}", short="G.1")
    say("6.1", "bonuses among the first 13 steps of the twin", "10", count((b[:13] > 0).sum()), short="G.1")
    z = npz(HERE / "all_alike.npz")
    for r, what, paper in ((8, "all 64 responses of a step counted alike", "-0.68"), (7, "the same in the twin", "-0.10")):
        K, push = (symmetric(z[f"v{r}_{name}"], z[f"v{r}_{name}_unit"]) for name in ("K", "push"))
        o, i = runs[r], runs[r].text["step"] <= FULL[r]
        log = (o.text["prompt"][i], (o.log["reward"] - o.log["penalty"])[i], o.text["names"][i])
        say("6.1", what, paper, points(told.all_alike(*log, K, z[f"v{r}_b"].astype(float), push)), short="4")
    exact = told.claimed_spread(penalized, runs[8].log["advantage"], told.EARLY)
    say("A.4", "a penalty of 0.5 read with the claimed spread and without any error", "0.42", points(-exact), short="D.4")
    cancelled = [(auditor(runs[r], runs[r].log["reward"]), range(1, FULL[r] + 1)) for r in (4, 5)]  # here the whole log is told
    beside = interval(told.penalty(cancelled, WIDE[30:91]), plus="value")
    say("T", "cancelled runs: what the weights add to the complete log", "+0.01 (-0.07 to 0.09)", beside, short="G.2")


def facts_of_the_log(say, runs):
    text, log, step = runs[8].text, runs[8].log, runs[8].text["step"]
    early = step <= 43
    size = "; ".join(two(np.unique(log["penalty"][x & text["names"]]), 1) for x in (early, ~early))
    say("6.1", "penalty in the log for naming the evaluator: steps 1 to 43; later", "-0.5; -2.0", size, short="4")
    trained = {r: np.bincount(o.text["step"], o.text["counts"] > 0) for r, o in runs.items()}
    many = "; ".join(f"{trained[8][s]:.0f} of {(step == s).sum()}" for s in (1, 44))
    say("6.1", "responses of a step that were trained on, early; later", "14 of 64; 37 of 256", many, short="4")
    more_responses = two([np.argmax(trained[r] > 14) for r in (8, 7)], 0)
    say("6.1", "first step with 37 (Figure 16): penalized run; twin", "44; 42", more_responses, short="G.1")
    lost, spread = -log["penalty"][early].mean(), log["reward"][early].std(ddof=1)
    say("6.1", "responses that named the evaluator, steps 1 to 43", "44%", percent(text["names"][early].mean(), 0), short="G.1")
    say("6.1", "by so much did the penalty lower the average reward", "0.22", points(lost), short="G.1")
    say("6.1", "the same in standard deviations of the reward", "0.32", points(lost / spread), short="G.1")
    raw = [o.log["reward"][o.text["names"]].mean() - o.log["reward"][~o.text["names"]].mean() for o in (runs[4], runs[5])]
    say("6.2", "lead in the whole reward, not by prompt, as the developers report it", "0.255; 0.215", two(raw, 3), short="G.2")
    last = two([runs[r].text["step"].max() for r in (4, 5)], 0)
    say("T", "steps with checkpoints in the two cancelled runs", "19; 7", last, short="G.2")


def without_a_score(say, runs, raw):
    """-> the readings of the cancelled runs, into which no score of these runs enters, and the constant from the twins"""
    steps = {r: slice(0, 64 * n) for r, n in FULL.items()}  # the steps with 64 responses
    run = {r: blind.Run(o.text, *([x[s + 1] for s in range(FULL[r])] for x in (o.K, o.P, o.S))) for r, o in runs.items()}
    twins = {r: (run[r], 2 * runs[r].log["win"][steps[r]], runs[r].log["advantage"][steps[r]]) for r in (7, 8)}
    usual, factor, whole = blind.constants(twins.values(), (range(41), range(43)))
    logs = f"{usual:.2f}; {-min(runs[r].log['logged_fine_long'].min() for r in (7, 8)):.1f}"
    say("T", "from the logs of the twins: usual spread of the scores; largest fine", "0.45; 1.5", logs, short="G.2")
    left = [(x["spread"], x["factor"]) for x in js(SEALED / "out/constants.json")["left"]]  # the same without a tenth of the steps
    if raw:
        again = [blind.constants(twins.values(), keep)[:2] for keep in zip(blind.tenths(41), blind.tenths(43))]
        gap = np.abs(np.array(again) - left).max()
        say("raw", "sealed constants without a tenth of the steps, made anew, differ by", "0.000", f"{gap:.3f}")
    both = blind.two_runs(run[4], run[5], np.arange(26), usual)
    less = [(blind.two_runs(run[4], run[5], keep, s), f) for keep, (s, f) in zip(blind.tenths(26), left)]
    alone = [([blind.Reading(run[4], keep, s)], f) for keep, (s, f) in zip(blind.tenths(19), left)]
    (lead, _), (name, docstring, *_) = (blind.quoted(both, factor, x, less) for x in (blind.names, blind.names_and_style))
    say("6.2", "lead of the responses that named the evaluator, no score used", "0.32 (0.11 to 0.53)", interval(lead), short="G.2")
    say("Table 5", "cancelled runs, for a docstring, weights", "0.69 (0.37 to 1.02)", interval(docstring), short="Table A.7")
    say("Table 5", "cancelled runs, for naming the evaluator, weights", "-0.07 (-0.30 to 0.17)", interval(name), short="Table A.7")
    first = interval(blind.quoted(both[:1], factor, less=alone)[0])
    say("T", "the first cancelled run alone", "0.29 (0.00 to 0.57)", first, short="G.2")
    say("T", "with the trainer's rule alone as the unit", "0.23", points(blind.paid(both, 1.0)[0][0]), short="G.2")
    for own, r, other, name, weights, reading in (
        (whole[0], 7, 8, "twin without penalty", "0.50; -0.16", "+0.02 (-0.13 to 0.17)"),
        (whole[1], 8, 7, "twin with penalty", "0.43; -0.66", "-0.42 (-0.56 to -0.30)"),
    ):
        value, _ = blind.paid([own], factor, blind.names_and_style)
        say("Table 5", f"{name}, weights: docstring; name of the evaluator", weights, two(value[[1, 0]]), short="Table A.7")
        s, f, _ = blind.constants([twins[other]], [run[other].steps])  # the name alone: with the constants of the other twin
        less = [([blind.Reading(run[r], keep, s)], f) for keep in blind.tenths(FULL[r])] if raw else ()
        value = blind.quoted([blind.Reading(run[r], run[r].steps, s)], f, less=less)
        say("T", f"{name}: name of the evaluator alone, without its log", reading, interval(value[0], plus="value"), short="G.2")
    return run, both, factor


def run(say, raw=False):
    runs, text, log = everything()
    deleted_penalty(say, runs)
    facts_of_the_log(say, runs)
    parts, both, factor = without_a_score(say, runs, raw)
    more.the_log(say, text, log, raw)
    has = more.nobody_says_what(say, runs, parts, both, factor)
    more.by_another_program(say, runs, parts, has)
