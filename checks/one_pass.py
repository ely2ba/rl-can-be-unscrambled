"""One pass of a later checkpoint: which response was rewarded, was this prompt or this response trained on, is the log right.

From: data/one_pass. This file holds Section 7.1. The others that it calls:
    one_pass_read.py       definitions (lift, pairs in the right order, intervals) and the two tables of all passes
    one_pass_single.py     single prompts and single responses, Section 7.2
    one_pass_lift.py       why the lift, and are the logged probabilities the true ones, Appendix N
    one_pass_log.py        checking a log, Section 7.3
    one_pass_sisters.py    two sister logs of which one leaves something out, Section 7.3
    one_pass_gradients.py  what a pass costs and what the gradients add, Section 7.4"""

import numpy as np

from checks import one_pass_gradients, one_pass_lift, one_pass_log, one_pass_single, one_pass_sisters
from checks.base import count, js, npz, percent
from checks.one_pass_read import ABANDONED, CODING_BEFORE, CODING_LATER, DROPPED, EXAM, FIRST_BEFORE, FIRST_LATER, HERE, SECOND_BEFORE
from checks.one_pass_read import SECOND_LATER, next_ones, of, pairs, read, share, span, tables, updates

TITLE = "One pass of a later checkpoint"
PLACES = "Section 7 and Appendix N; short version: Section 6 and Appendix N"


def after_the_training(say):
    """Coding-32B, steps 100 to 119, read by the next checkpoint"""
    a, b = next_ones("Coding-32B")
    n = lambda *x: say("7.1", *x, short="N.2")
    unequal = np.isin(a.prompt, [p for p in np.unique(a.prompt) if np.ptp(a.reward[a.prompt == p]) > 1e-6])
    good = a.reward >= 4  # a passed test earns four points, the format up to one
    say("Fig. 24", "responses and prompts with different rewards", "526, 33", f"{unequal.sum()}, {len(np.unique(a.prompt[unequal]))}")
    say("Fig. 24", "not rewarded, rewarded", "96, 430", f"{(unequal & ~good).sum()}, {(unequal & good).sum()}")
    less = np.exp(-np.median(a.d[unequal & ~good]))
    say("7", "an unrewarded one becomes less likely by (median, millions)", "1.8", f"{less / 1e6:.1f}")
    age = [(x, x.checkpoint - x.step) for x in (a, b)]
    n("pairs in order one step after the training", "98%", percent(share(*(pairs(x, keep=u == 1) for x, u in age)), 0))
    n("pairs in order from the third to the tenth step", "99.9%", percent(share(*(pairs(x, keep=u > 2) for x, u in age))))
    both = np.concatenate([pairs(a), pairs(b)])
    n("prompts and pairs of these twenty steps", "57, 1,826", f"{(both[:, 1] > 0).sum()}, {count(both[:, 1].sum())}")
    before = sorted(share(pairs(read(*x), sign=-1)) for x in CODING_BEFORE)
    n("before the training: the four lower readings", "48% to 54%", span(before[:4]))
    n("before the training: the other two", "60%, 67%", ", ".join(percent(x, 0) for x in before[4:]))
    n("both stretches of Coding-32B, more than", "99%", f"{int(100 * min(share(pairs(a)), share(pairs(b))))}%")


def other_runs(say):
    n = lambda *x: say("7.1", *x, short="N.2")
    n("Repair-32B and Repair-30B", "100 of 100", of(pairs(read("repair32_recent", 179)), pairs(read("repair30_recent_used", 130))))
    first, second = next_ones("Tests-32B, first run"), next_ones("Tests-32B, second run")
    tests = [*first, *second]
    n("Tests-32B, first and second run", "88%, 86%", ", ".join(percent(share(*map(pairs, x)), 0) for x in (first, second)))
    task = [pairs(x, reward=x.reward // 4) for x in tests]
    form = [pairs(x, keep=k) for x in tests for k in (x.reward >= 4, x.reward < 4)]
    for what, x, printed in (("solved task", task, "93% of 5,874"), ("format alone", form, "51% of 969")):
        n(f"Tests-32B, pairs that differ by the {what}", printed, f"{percent(share(*x), 0)} of {count(np.concatenate(x)[:, 1].sum())}")
    rewards = [x.reward[x.prompt == p] for x in tests for p in np.unique(x.prompt)]
    slips, times = np.unique([abs(a - b) for x in rewards for a in x for b in x if 0 < abs(a - b) < 2], return_counts=True)
    n(
        "points for a solved task; for a slip in the format, usually",
        "4; 0.25",
        f"{max(map(max, rewards)) - 1:g}; {slips[times.argmax()]:g}",
    )
    one = [[read(*x)] for x in (("contest_A", 0), ("contest_B", 0), ("repair32_recent", 179), ("repair30_recent_used", 130))]
    runs = [share(*map(pairs, x)) for x in (next_ones("Coding-32B"), first, second, *one)]
    say("-", "all runs at the next checkpoint, lowest and highest", "7: 84% to 100%", f"{len(runs)}: {span(runs)}", short="6")


def reward_or_right_answer(say):
    """Coding-32B, steps 100 to 119. The public log marks who tricked the tests and who solved the task; calls of exit were read off
    the texts, and a guess from the texts was learned on steps 60 to 99 (programs/one_pass/text_guess.py)"""
    z, (a, b) = npz(HERE / "coding_answers.npz"), next_ones("Coding-32B")
    good = np.append(a.reward, b.reward) >= 4
    here = ", ".join(count(x.sum()) for x in (good, good & z["tricked"], good & z["solved"]))
    say("7.1", "rewarded, by the trick, by solving the task", "1,121, 1,119, 2", here, short="6")
    n = len(a.reward)
    tried = np.concatenate([pairs(x, keep=k, reward=x.reward // 4) for x, k in ((a, z["calls_exit"][:n]), (b, z["calls_exit"][n:]))])
    here = f"{percent(share(tried))} of {count(tried[:, 1].sum())}"
    say("7.1", "both tried the trick and one was paid", "99.9% of 1,477", here, short="6")
    a.guess, b.guess = z["text_guess"][:n], z["text_guess"][n:]
    say(
        "7.1",
        "a guess from the text, learned on earlier steps",
        "79%",
        percent(share(pairs(a, "guess"), pairs(b, "guess")), 0),
        short="N.2",
    )


def never_trained_on(say):
    n = lambda *x: say("7.1", *x, short="N.2")
    for name, right in (("recent_used", 40), ("older_used", 33), ("recent_dropped", 23), ("older_dropped", 20)):
        n(f"Repair-30B, {name.replace('_', ' ')} prompts, one pair each", f"{right} of 40", of(pairs(read(f"repair30_{name}", 130))))
    n("answers to the examination that were read", "857", count(sum(len(read(*x).d) for x in EXAM[:2])))
    n("the five passes over them, lift", "46% to 61%", span([share(pairs(read(*x))) for x in EXAM]))
    trained = [*next_ones("Coding-32B"), *(read(*x) for x in CODING_LATER[:3])]
    n("the same checkpoints, responses that were trained on", "96% to 100%", span([share(pairs(x)) for x in trained]))
    n("the five passes, plain change", "62% to 66%", span([share(pairs(read(*x), "d")) for x in EXAM]))
    exam = [read(*x) for x in EXAM[:2]]
    for x in exam:
        x.short = -x.tokens
    say("N", "examination: the shorter answer was rewarded", "70%", percent(share(*(pairs(x, "short") for x in exam)), 0), short="N.2")
    n("the abandoned attempt, finished model", "49%", percent(share(pairs(read(*ABANDONED[1]))), 0))
    say("Table 10", "the abandoned attempt, next checkpoint", "53%", percent(share(pairs(read(*ABANDONED[0]))), 0))


def how_long(say):
    """pairs pooled by the number of updates since the training, as in Figure 25"""
    printed = {
        "Coding-32B": ("57%", ((1, 10, "99.6%"), (21, 50, "99%"), (61, 97, "95%"))),
        "Tests-32B, first run": ("50%", ((1, 10, "88%"), (31, 40, "83%"), (262, 300, "85%"))),
        "Tests-32B, second run": ("48%", ((1, 10, "86%"), (211, 250, "77%"))),
    }
    passes = zip(printed, (CODING_BEFORE, FIRST_BEFORE, SECOND_BEFORE), (CODING_LATER, FIRST_LATER, SECOND_LATER))
    for run, before, later in passes:
        first, rest = printed[run]
        say("Fig. 25", f"{run}, before the training", first, percent(share(*(pairs(read(*x), sign=-1) for x in before)), 0))
        after = [*next_ones(run), *(read(*x) for x in later)]
        for low, high, number in rest:
            x = share(*(pairs(r, keep=(updates(r) >= low) & (updates(r) <= high)) for r in after))
            say("Fig. 25", f"{run}, {low} to {high} updates after it", number, percent(x, number.count(".")), short="N.2")
    never = [pairs(read(*x)) for x in (*EXAM, *ABANDONED, *DROPPED[1:])] + [pairs(read(*DROPPED[0]), sign=-1)]
    say("Fig. 25", "never trained on", "53%", percent(share(*never), 0))
    late = [share(pairs(read(*x))) for x in (*FIRST_LATER[1:], *SECOND_LATER)]
    say("7.1", "finished Tests-32B models, single stretches", "69% to 88%", span(late), short="6")
    worth = []
    for run, last, later in (("tests1", 400, FIRST_LATER[1:]), ("tests2", 390, SECOND_LATER)):
        rate = np.array(js(HERE / "trainer.json")[run]["rate"])
        worth += [rate[s + 1 : last + 1].sum() / rate[101] for x in later for s in read(*x).step]
    here = f"{min(worth):.0f} to {max(worth):.0f}"
    say("7.1", "their updates since then, counted at the learning rate of step 100", "57 to 124", here, short="N.2")


def run(say, raw=False):
    for part in (after_the_training, other_runs, reward_or_right_answer, never_trained_on, how_long):
        part(say)
    one_pass_single.run(say)
    one_pass_lift.run(say)
    one_pass_log.run(say, raw)
    one_pass_sisters.run(say)
    one_pass_gradients.run(say)
    tables(say)
