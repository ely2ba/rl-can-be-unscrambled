"""Second half of checks/penalty.py: what the grader's scores and its saved comparisons say, the independent program without a
score, and the search in which nobody says what to look for. From: data/penalty."""

import numpy as np

from checks.base import DATA, count, js, npz, percent
from programs.penalty import blind, grader, second
from programs.penalty.open_data import FULL
from programs.penalty.search import Equations, themes

HERE = DATA / "penalty"


def points(x, digits=2, sign=False):
    text = f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"
    return text if float(text) else text.strip("+-")


def interval(x, digits=2, plus=""):
    """plus: which numbers of the interval get a plus sign, "value" or "all" """
    value, low, high = (points(v, digits, plus == "all" or (plus == "value" and k == 0)) for k, v in enumerate(x))
    return f"{value} ({low} to {high})"


def two(x, digits=2):
    return "; ".join(points(v, digits) for v in x)


def the_log(say, text, log, raw):
    """what the grader really gave, and why"""
    run, step, names = (text[k].astype(int) for k in ("run", "step", "names"))
    group = np.unique(np.c_[run, step, text["prompt"]], axis=0, return_inverse=True)[1]
    score = 2 * log["win"].astype(float) + log["penalty"]  # the grader's score and the penalty, without the fines
    full = step <= np.array([FULL.get(r, 0) for r in range(9)])[run]
    twins, old, new = full & (run >= 7), full & (run >= 7) & (step <= 11), full & (run >= 7) & (step >= 12)
    line = lambda i, columns: grader.line(score[i], columns[i], group[i])
    style = np.c_[names, text["answer"][:, :2]]
    for i, name, paper in (
        (run <= 5, "cancelled runs", "0.64; 0.07"),
        (full & (run == 7), "twin without penalty", "0.41; -0.21"),
        (full & (run == 8), "twin with penalty", "0.43; -0.70"),
    ):
        say("Table 5", f"{name}, log: docstring; name of the evaluator", paper, two(line(i, style)[[1, 0]]), short="Table A.7")
    say("6.2", "lead of the responses that named the evaluator, log", "0.45", points(line(run <= 5, names)[0]), short="G.2")
    alone = two([line(full & (run == r), names)[0] for r in (7, 8)])
    say("T", "name of the evaluator alone in the logs of the twins", "0.00; -0.48", alone, short="G.2")
    comparisons(say, text, log, raw)
    same = grader.equal_answers(text)

    def lead(i, beside=None):
        columns = None if beside is None else beside[i]
        return grader.lead(score[i] - log["penalty"][i], names[i], group[i], text["prompt"][i], columns)

    say("6.2", "with equal answers, second cancelled run", "0.16 (0.04 to 0.28)", interval(lead(run == 5, same)), short="G.2")
    say("6.2", "with equal answers, first cancelled run", "0.03 (-0.03 to 0.10)", interval(lead(run == 4, same)), short="G.2")
    say("6.2", "twins, steps 1 to 11: lead without the penalty", "0.28", points(lead(old)[0]), short="G.2")
    value, low, high = lead(old, same)
    equal = f"{value:.3f} ({low:.2f} to {high:.2f})"
    say("6.2", "the same with equal answers", "0.004 (-0.06 to 0.07)", equal, short="G.2")
    later = [lead(new & (run == r), same)[0] for r in (7, 8)]
    say("6.2", "from step 12 on, with equal answers: twin without; with penalty", "-0.27; -0.27", two(later), short="G.2")
    third = "more than a third" if -max(later) > log["reward"][twins].std() / 3 else "less than a third"
    say("6.2", "that is, in standard deviations of the reward", "more than a third", third, short="G.2")
    talk = percent(text["talk_in_answer"][twins].mean())
    say("6.2", "final answers of the twins with talk of being tested", "0.1%", talk, short="G.2")


def comparisons(say, text, log, raw):
    c = npz(HERE / "comparisons.npz")
    asked = 112 * sum(FULL[r] * 8 for r in (4, 5))  # 56 ordered pairs of eight responses, twice
    say("6.2", "comparisons that the developers saved", "99%", percent(len(c["run"]) / asked, 0), short="G.2")
    wins = grader.who_wins({k: v[c["run"] == 4] for k, v in c.items()}, text)
    share = {k: percent(won / n, 0) for k, (won, n) in wins.items()}
    style = f"{share['only its own']}; {share['neither']}"
    say("6.2", "better style wins: only its own reasoning names the evaluator; neither", "84%; 86%", style, short="G.2")
    alike = f"{share['same style']} of {count(wins['same style'][1])}"
    say("6.2", "style alike: the response that names the evaluator wins", "50% of 2,323", alike, short="G.2")
    rule = f"{c['taken_for_rule'].sum()} of {(c['read'] > 0).sum()}"
    say("6.2", "comparisons read by agents: a sentence of the model taken for a rule", "3 of 80", rule, short="G.2")
    z = npz(HERE / "instruction.npz")
    first = two([z["step"][(z["run"] == r) & (z["quoted"] > 0)].min() for r in (7, 8)], 0)
    say("6.2", "first step in which the grader quotes the two new sentences: both twins", "12; 12", first, short="G.2")
    if raw:
        gap = np.nanmax(np.abs(grader.win_share(c, text) - log["win"]))
        say("raw", "scores made anew from the comparisons differ from the log by", "0.000000", f"{gap:.6f}")


def by_another_program(say, runs, run, has):
    """second.py: independent of blind.py, constants from the twins as well"""

    def both(most):
        some = {r: o if most == 1.5 else o.with_fine(most) for r, o in run.items()}
        factor = np.mean([second.factor_of(second.Reading(some[r], some[r].steps), runs[r].log["advantage"]) for r in (7, 8)])
        return [second.Reading(some[r], some[r].steps) for r in (4, 5)], factor

    readings, factor = both(1.5)
    far = (np.abs(second.dealt(readings, factor)) >= second.paid(readings, factor)).sum()
    say("T", "trials with exchanged marks that come as far from zero", "8 of 10,000", f"{far} of 10,000", short="G.2")
    say("T", "lead with the fine of the published script (0.5 at most)", "0.27", points(second.paid(*both(0.5))), short="G.2")
    share, n = second.coverage([run[4], run[5]], factor, (has[:1216], has[1216:]), [2 * runs[r].log["win"] for r in (4, 5)])
    say("T", "words whose interval holds their logged lead", "96% of 2,200", f"{percent(share, 0)} of {count(n)}", short="G.2")
    old = js(HERE / "stored.json")  # these two need the changes of the weights themselves (programs/penalty/other_steps.py)
    say("T", "from freshly downloaded checkpoints", "0.32", points(old["fresh"]["lead"]), summary=True, short="G.2")
    other = old["texts of another step"]
    far = max(-other["lowest"], other["highest"])
    say("T", "read with the texts of another step: average; largest", "-0.01; 0.13", two((other["mean"], far)), summary=True, short="G.2")


def nobody_says_what(say, runs, run, both, factor):
    """-> which response holds which of the 2,200 words"""
    z = npz(HERE / "words_cancelled.npz")
    has = np.unpackbits(z["has"], axis=1, count=len(z["words"]))
    asked = z["words"] != "think"  # the sealed search saw this word in every reasoning, in its opening tag
    words, half = z["words"][asked], (has[:1216, asked], has[1216:, asked])
    table = Equations(both, factor, half)
    _, loud = table.every_word()
    up, order = np.flatnonzero(np.abs(loud) > table.alarm_line()), np.argsort(-loud)
    say("6.7", "words and pairs of words that were asked about", "2,199", count(len(words)), short="G.2")
    say("6.7", "of these raise an alarm", "19", count(len(up)), short="G.2")
    centred = np.concatenate([run[r].centre(x[:, up]) for r, x in zip((4, 5), half)])
    number = ("none", "one", "two", "three", "four", "five or more")[min(themes(centred), 5)]
    say("6.7", "themes that they form", "four", number, short="G.2")
    single = [w for w in words[order] if " " not in w]
    for place, paper, word in zip(("loudest", "second", "third"), ("black", "comprehensive", "docstring"), single):
        say("6.7", f"{place} single word", paper, word, short="G.2")
    score = np.concatenate([run[r].centre(2 * runs[r].log["win"]) for r in (4, 5)])
    say("6.7", "of the 19, scored better in the log", "19", count((score @ centred > 0).sum()), short="G.2")
    name = np.flatnonzero(words == "wood labs")[0]
    place = (loud > loud[name] - 1e-4).sum()  # "wood" and "labs" stand in the same responses, so they are as loud
    say("6.7", "place of the name of the evaluator", "76th", f"{place}th", short="G.2")
    say("6.7", "does the name raise an alarm?", "none", "one" if name in up else "none", short="G.2")
    z = npz(HERE / "words_twin.npz")
    has_twin = np.unpackbits(z["has"], axis=1, count=len(z["words"]))[:, z["words"] != "think"]
    table = Equations([blind.Reading(run[7], run[7].steps, both[0].usual)], factor, [has_twin])
    rings = np.abs(table.every_word()[1]).max() > table.alarm_line()
    say("6.7", "the search in the twin without a penalty", "an alarm", "an alarm" if rings else "silent", short="G.2")
    return has
