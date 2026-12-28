"""Rewards of single responses read from LoRA adapters, and the guess from the text that the paper sets beside them.

From: data/lora_runs (one row per response: logged reward, reading of the weights, guess from the text).
Single layers are counted in checks/lora_runs_layers.py; what text and weights know together, in checks/lora_runs_text.py.
Of the two Tests-32B runs only the totals of the weights exist."""

import numpy as np

from checks.base import DATA, count, js, npz, percent
from checks.lora_runs_layers import layers
from checks.lora_runs_text import columns_only, disagree

TITLE = "Rewards read from LoRA adapters"
PLACES = "Sections 3.2 and 5.3, Appendix C; short version: Table 1 and Appendix F"
D = DATA / "lora_runs"
CODING, SALES = ("parent", "run-1", "run-2", "run-3", "run-4"), ("s0", "s1", "s2", "s23")
TABLE = dict(where="Table 14", short="Table A.5")


def by_prompt(reading, reward, prompt):
    """per prompt: pairs named rightly and all pairs. A pair: two responses to one prompt with different logged rewards;
    right: the better-rewarded one has the larger reading; a tie counts one half"""
    place = np.unique(prompt, return_inverse=True)[1]
    order, rows = np.argsort(place, kind="stable"), []
    for group in np.split(order, np.flatnonzero(np.diff(place[order])) + 1):
        better = reward[group][:, None] - reward[group][None] > 1e-6
        if better.any():
            gap = reading[group][:, None] - reading[group][None]
            rows.append((((gap > 0) + 0.5 * (gap == 0))[better].sum(), better.sum()))
    return np.array(rows, float)


def share(rows):
    return rows[:, 0].sum() / rows[:, 1].sum()


def interval(rows, tries=2000):
    """95% interval: prompts drawn again"""
    dice, shares = np.random.default_rng(0), []
    for _ in range(tries // 100):
        right, total = rows[dice.integers(len(rows), size=(100, len(rows)))].sum(1).T
        shares.append(right / total)
    return np.quantile(np.concatenate(shares), (0.025, 0.975))


def line(rows):
    low, high = interval(rows)
    return f"{percent(share(rows))} ({100 * low:.1f}-{100 * high:.1f})"


def span(found, k):
    """smallest and largest share of a set, as Table 1 of the short version prints them"""
    return "{:.0f}-{:.0f}%".format(*sorted(100 * f[k] for f in found))


def names(*columns):
    """one name per prompt; the intervals draw the prompts in the order of these names"""
    return np.array(["|".join(map(str, row)) for row in zip(*columns)])


def number(*columns):
    """one number per prompt, from run, step and prompt; the intervals of the guesses draw the prompts in this order"""
    return sum(c.astype(np.int64) * 10**k for c, k in zip(columns[::-1], (0, 5, 9)))


def coding(say):
    z = npz(D / "coding.npz")
    prompt = names(np.array(CODING)[z["run"]], z["step"], z["prompt"])
    plain = number(z["run"], z["step"], z["prompt"])
    rows, text = by_prompt(z["reading"], z["advantage"], prompt), by_prompt(z["guess"], z["advantage"], plain)
    say(what="Coding-32B, five runs: pairs", paper="39,274", here=count(rows[:, 1].sum()), **TABLE)
    say(what="  accuracy of the weights, no reward used", paper="95.6% (95.0-96.1)", here=line(rows), **TABLE)
    say(what="  text alone", paper="83.5% (82.5-84.5)", here=line(text), **TABLE)
    passed = z["passed"].astype(float)
    decided, by_text = by_prompt(z["reading"], passed, prompt), by_prompt(z["guess"], passed, plain)
    say(what="  pass against fail: pairs", paper="29,742", here=count(decided[:, 1].sum()), **TABLE)
    say("5.3", "  pass against fail: accuracy of the weights", "99.8%", percent(share(decided)), short="Table A.5")
    say(what="  pass against fail: text alone", paper="87.7% (86.6-88.7)", here=line(by_text), **TABLE)
    # a pair in which both passed or both failed differs only in the partial score for the format of the reasoning
    same = [by_prompt(np.where(passed == k, z["reading"], np.nan), np.where(passed == k, z["advantage"], np.nan), prompt) for k in (0, 1)]
    wrong, partial = np.diff(rows.sum(0))[0], sum(np.diff(s.sum(0))[0] for s in same)
    say("5.3", "  most errors concern pairs with the same test result", "yes", "yes" if partial > wrong / 2 else "no", short="F")
    first = share(by_prompt(z["first_reading_others"], z["advantage"], prompt))
    say("5.3", "  first reading, direction from the sister runs", "94.3%", percent(first), short="F")
    blind = names(z["blind_run"], z["blind_step"], z["blind_prompt"])
    alone = [percent(share(by_prompt(z["blind_reading"], z[k].astype(float), blind))) for k in ("blind_reward", "blind_passed")]
    say("C", "  the two runs that were read blind", "93.7%", alone[0], short="F")
    say("C", "  the same, pass against fail", "99.4%", alone[1], short="F")
    step = np.unique(number(z["run"], z["step"], 0 * z["prompt"]), return_inverse=True)[1]
    size = np.array([z["reading"][step == s].std() for s in range(step.max() + 1)])  # the unit of a reading differs from step to step
    disagree(say, z["reading"] / size[step].astype(float), z["guess"].astype(float), z["advantage"], plain)


def sales(say, stored):
    z = npz(D / "sales.npz")
    prompt, read, trained = names(np.array(SALES)[z["run"]], z["step"], z["prompt"]), np.isfinite(z["reading"]), z["trained"]
    rows = by_prompt(z["reading"][read], z["advantage"][read], prompt[read])
    say(what="Sales-27B, four runs: pairs", paper="5,938", here=count(rows[:, 1].sum()), **TABLE)
    say(what="  accuracy, direction from the three other runs", paper="99.9% (99.7-100.0)", here=line(rows), **TABLE)
    say(
        what="  text alone",
        paper="99.0%",
        here=percent(share(by_prompt(z["guess"][trained], z["advantage"][trained], prompt[trained]))),
        **TABLE,
    )
    say("5.3", "  first reading", "93.4%", percent(stored["Sales-27B, first reading"]), summary=True, short="F")


def judged(say):
    z, found = npz(D / "judged.npz"), {}
    for v, name, pairs, weights, text in (
        ("v8", "penalized run", ("301", "9,631"), "89.7% (86.3-92.9)", "68.4% (66.9-69.9)"),
        ("v7", "twin run", ("377", "13,024"), "85.7% (81.9-89.2)", "61.5% (60.0-62.9)"),
    ):
        a = {k: z[f"{v}|{k}"] for k in ("step", "prompt", "reading", "advantage", "all_step", "all_prompt", "all_reward", "all_guess")}
        rows = by_prompt(a["reading"], a["advantage"], number(a["step"], a["prompt"]))
        guess = by_prompt(a["all_guess"], a["all_reward"], number(a["all_step"], a["all_prompt"]))
        say(what=f"Judged-49B, {name}: pairs", paper=pairs[0], here=count(rows[:, 1].sum()), **TABLE)
        say(what="  accuracy, direction from other steps", paper=weights, here=line(rows), **TABLE)
        say(what="  text alone: pairs", paper=pairs[1], here=count(guess[:, 1].sum()), **TABLE)
        say(what="  text alone", paper=text, here=line(guess), **TABLE)
        found[v] = share(rows), share(guess)
    say("", "Judged-49B, two runs: weights", "86-90%", span(found.values(), 0), short="Table 1")
    say("", "Judged-49B, two runs: text", "61-68%", span(found.values(), 1), short="Table 1")


def tests(say):
    z, guesses = npz(D / "tests.npz"), []
    for i, name, pairs, weights, text in (
        (1, "first run", ("12,132", "14,942"), "76.4% (74.4-78.5)", "72.4% (70.1-74.8)"),
        (2, "second run", ("45,293", "63,154"), "69.8% (68.9-70.8)", "77.1% (76.1-78.0)"),
    ):
        step, group, task, passed, form, tags, guess, reading = (
            z[f"{i}|{k}"] for k in ("step", "prompt", "task", "passed", "format", "format_from_tags", "guess", "reading")
        )
        reward = 4.0 * passed + form  # 4 for passing the tests, 1 for the right format
        # the weights: steps 0 to 319 and 0 to 379; in the second run a wrong format can still earn 0.25 or 0.75
        read, finer = np.isfinite(reading), 4.0 * passed + tags
        rows = by_prompt(reading[read], (reward if i == 1 else finer)[read], number(step[read], group[read]))
        say(what=f"Tests-32B, {name}: pairs", paper=pairs[0], here=count(rows[:, 1].sum()), **TABLE)
        accuracy = share(rows)
        say(what="  accuracy, direction from other steps", paper=weights, here=line(rows), **TABLE)
        rows = by_prompt(guess, reward, number(step, task))
        say(what="  text alone: pairs", paper=pairs[1], here=count(rows[:, 1].sum()), **TABLE)
        say(what="  text alone", paper=text, here=line(rows), **TABLE)
        guesses.append((accuracy, share(rows)))
    say("", "Tests-32B, two runs: weights", "70-76%", span(guesses, 0), short="Table 1")
    say("", "Tests-32B, two runs: text", "72-77%", span(guesses, 1), short="Table 1")
    better = [name for name, (weights, text) in zip(("first run", "second run"), guesses) if text > weights]
    say("5.3", "  the text is the better guide in", "second run", " and ".join(better))


def contest(say):
    z = npz(D / "contest.npz")
    rows = by_prompt(z["reading"], z["score"], names(z["names"][z["run"]], z["step"], z["prompt"]))
    say(what="Contest-27B, 13 runs: pairs", paper="82,126", here=count(rows[:, 1].sum()), **TABLE)
    say(what="  accuracy, direction from other steps", paper="71.7% (71.1-72.3)", here=line(rows), **TABLE)
    say(
        what="  text alone",
        paper="86.5% (85.9-87.0)",
        here=line(by_prompt(z["guess"], z["score"], number(z["run"], z["step"], z["prompt"]))),
        **TABLE,
    )


def math(say):
    z = npz(D / "math.npz")
    prompt = np.arange(300 * 32).repeat(16)
    rows, text = by_prompt(z["reading"].ravel(), z["reward"].ravel(), prompt), by_prompt(columns_only(z), z["reward"].ravel(), prompt)
    say(what="Math-32B: pairs", paper="126,522", here=count(rows[:, 1].sum()), **TABLE)
    say(what="  accuracy, direction from the other half of the prompts", paper="61.6% (60.9-62.3)", here=line(rows), **TABLE)
    say(what="  text alone", paper="80.9% (80.0-81.8)", here=line(text), **TABLE)
    say("5.3", "lowest accuracy with checkpoints 640 or more responses apart", "62%", percent(share(rows), 0), short="Table 1")


def far_apart(say):
    """two runs, each read in five windows that begin at different steps, checkpoints 10 and 20 steps of 64 responses apart"""
    z, accuracy = npz(DATA / "distance" / "coding32b.npz"), {10: [], 20: []}
    for steps, found in accuracy.items():
        for run in np.unique(z["far_run"]):
            own, rows = z["far_run"] == run, []
            for reading in z["far_reading"][own, np.flatnonzero(z["steps_apart"] == steps)[0]].T:
                seen = np.isfinite(reading)
                rows.append(by_prompt(reading[seen], z["far_reward"][own][seen], z["far_prompt"][own][seen]))
            found.append(share(np.concatenate(rows)))
    here = " and ".join(percent(np.mean(found), 0) for found in accuracy.values())
    say("5.3", "Coding-32B, checkpoints 640 and 1,280 responses apart", "93% and 88%", here)


def run(say, raw=False):
    stored = js(D / "totals.json")
    coding(say)
    sales(say, stored)
    judged(say)
    tests(say)
    contest(say)
    math(say)
    far_apart(say)
    layers(say)
