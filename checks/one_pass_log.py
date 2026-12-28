"""Used by checks/one_pass.py: rewards that went to the wrong responses, and single wrong entries (Section 7.3 and "How wrong entries
are noticed" in Appendix N). The log is changed, never the training."""

import sys

import numpy as np

from checks.base import ROOT, count, js, percent
from checks.one_pass_read import HERE, NEXT, next_ones, pairs, read, share, span

sys.path.insert(0, str(ROOT / "programs" / "one_pass"))
import wrong_entries as trials  # noqa: E402  the model of a reading and the trials with it


def moved_on(say):
    """the rewards of a step slip by one, two or three places inside every prompt"""
    correct, wrong, below = [], [], 0
    for run in NEXT:
        mine, slipped = [], []
        for r in next_ones(run):
            for step in np.unique(r.step):
                k = r.step == step
                if pairs(r, keep=k)[:, 1].sum() == 0:
                    continue
                mine.append(share(pairs(r, keep=k)))
                for places in (1, 2, 3):
                    reward = r.reward.copy()
                    for p in np.unique(r.prompt[k]):
                        reward[r.prompt == p] = np.roll(r.reward[r.prompt == p], places)
                    slipped.append(share(pairs(r, keep=k, reward=reward)))
        below += (np.array(slipped) < min(mine)).sum()
        correct, wrong = correct + mine, wrong + slipped
    say("7.3", "correct steps, share of pairs in order", "59: 69% to 100%", f"{len(correct)}: {span(correct)}", short="N.4")
    say("7.3", "rewards that slipped: share, median", "16% to 84%, 48%", f"{span(wrong)}, {percent(np.median(wrong), 0)}", short="N.4")
    say("7.3", "of these below every correct step of the run", "177 of 177", f"{below} of {len(wrong)}", short="Table 3")
    say("7.4", "with 19 trusted steps, a correct one is accused once in", "20", count(19 + 1), short="N.1")


def as_good_as_tests_32b(say):
    """how many wrong entries make the log of Coding-32B look like the correct one of Tests-32B?"""
    tests, dice, distance = share(pairs(read("tests1_100", 110))), np.random.default_rng(7), {}
    for wrong in range(1, 7):
        x = []
        for r in next_ones("Coding-32B") * 25:
            bad = dice.random(len(r.reward)) < wrong / 100
            x.append(pairs(r, reward=r.reward + bad * np.where(r.reward >= 4, -4, 4)))
        distance[wrong] = abs(share(*x) - tests)
    say("7.3", "wrong entries that make it look like the correct Tests-32B", "3%", f"{min(distance, key=distance.get)}%", short="N.4")


def wrong_entries(say, raw):
    n = lambda *x, **k: say("7.3", *x, short="N.4", **k)
    stored = js(HERE / "wrong_entries.json")
    own = {name: np.log(x) for name, x in stored["constants"].items()}
    other = {"coding_100": own["coding_110"], "coding_110": own["coding_100"]}  # the constants always come from the other stretch
    correct, shuffled = trials.shuffled(other)
    n("a prompt with shuffled rewards is noticed", "84%", percent(np.mean(shuffled > trials.line_for_one_log_in_100(correct)), 0))
    n("correct prompts behind the alarm line", "80", count(sum(len(np.unique(r.prompt)) for r in next_ones("Coding-32B"))))
    n("5% of the entries wrong, noticed with 128 responses", "98%", percent(trials.share_noticed(other, 0.05, 128), 0))
    evidence = stored["evidence with 5% wrong entries"]
    for (what, x), printed in zip(evidence.items(), ("25 of 30", "1 of 30", "0 of 30")):
        n(f"no correct stretch at hand: {what}", printed, f"{sum(e > trials.EVIDENCE for e in x)} of {len(x)}", summary=True)
    if raw:
        again = max(np.abs(trials.fit(trials.Stretch(name, trials.NEXT[name])) - own[name]).max() for name in own)
        say("raw", "the four constants fitted again differ by at most", "0.001", "0.001" if again < 1e-3 else f"{again:.3f}")
        first = "Coding-32B, next checkpoint"
        again = np.abs(np.array(trials.trials(6)[first]) - evidence[first][:6]).max()
        say("raw", "six of the trials made again differ by at most", "0.05", "0.05" if again < 0.05 else f"{again:.2f}")


def run(say, raw=False):
    moved_on(say)
    as_good_as_tests_32b(say)
    wrong_entries(say, raw)
