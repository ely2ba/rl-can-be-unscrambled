"""Rewards of single responses, read from the output matrix when all weights are trained.

From: experiments/blind_reading (the sealed reading of Repair-32B), data/full_weights (the trainer's rewards, the readings of
both Repair-30B runs and of the imitation run, the guesses from the text; one row per response). The words, the equations and
the constants are in full_weights_more.py. With --raw one interval of the first Repair-30B run is read again in all variants
of Appendix B."""

import numpy as np

from checks import full_weights_more
from checks.base import DATA, EXPERIMENTS, count, npz, percent

TITLE = "Rewards read from the output matrix, all weights trained"
PLACES = "Sections 3.1 and 5.1 to 5.5, Appendices A.1, B and C; short version: Section 3, Appendices D, E and F"
HERE, SEALED = DATA / "full_weights", EXPERIMENTS / "blind_reading"
TABLE_15 = {  # as printed: pairs, share on which the two sources disagree, weights right then, both added
    "Repair-32B, steps 20 to 179": ("22,739", "15.5%", "83.6% (81.5–85.6)", "98.3% (98.0–98.6)"),
    "Repair-30B, first run": ("38,735", "18.4%", "69.1% (67.2–70.9)", "97.4% (97.2–97.7)"),
    "Repair-30B, second run, prompts trained on": ("29,840", "18.0%", "64.0% (61.7–66.3)", "97.7% (97.4–98.0)"),
    "Repair-30B, second run, prompts dropped": ("8,602", "50.7%", "7.7% (6.5–9.0)", "82.9% (81.5–84.4)"),
}


class Pairs:
    """All pairs of a better and a worse rewarded response to the same prompt, among the responses in `keep`."""

    def __init__(self, reward, prompt, keep):
        self.rows = np.flatnonzero(keep)
        self.rows = self.rows[np.argsort(prompt[self.rows], kind="stable")]
        found = []
        for g in np.split(self.rows, np.flatnonzero(np.diff(prompt[self.rows])) + 1):
            i, j = np.nonzero(reward[g][:, None] > reward[g][None])
            if len(i):
                found.append((g[i], g[j], np.full(len(i), len(found))))
        self.better, self.worse, self.which = map(np.concatenate, zip(*found))
        self.n = len(self.which)

    def right(self, reading):
        """1 where the better one has the larger reading; a tie counts one half"""
        d = reading[self.better].astype(float) - reading[self.worse]
        return (d > 0) + 0.5 * (d == 0)

    def share(self, value, among=None):
        """share of pairs, its standard error and its 95% interval; prompts are drawn again 2,000 times"""
        won, all_ = np.bincount(self.which, value), np.bincount(self.which, among)
        draws = np.random.default_rng(0).integers(len(won), size=(2000, len(won)))
        again = won[draws].sum(1) / all_[draws].sum(1)
        return won.sum() / all_.sum(), again.std(), np.percentile(again, [2.5, 97.5])

    def line(self, value, among=None):
        share, _, (low, high) = self.share(value, among)
        return f"{percent(share)} ({100 * low:.1f}–{100 * high:.1f})"

    def error(self, reading):
        return f"{100 * self.share(self.right(reading))[1]:.1f}"


def disagree(say, name, p, text, weights):
    """Table 15: the pairs on which the two sources name different responses; and both added, nothing fitted"""
    paper, spread = TABLE_15[name], lambda v: (v - v.mean()) / v.std()
    both = np.full(len(text), np.nan)
    both[p.rows] = spread(text[p.rows].astype(float)) + spread(weights[p.rows].astype(float))
    by_text, by_weights = p.right(text), p.right(weights)
    only_weights = (1 - by_text) * by_weights
    apart = only_weights + by_text * (1 - by_weights)
    say("Table 15", f"{name}: pairs", paper[0], count(p.n), short="Table A.6")
    say("Table 15", "  text and weights disagree", paper[1], percent(apart.mean()), short="Table A.6")
    say("Table 15", "  weights right then", paper[2], p.line(only_weights, apart), short="Table A.6")
    say("Table 15", "  both added", paper[3], p.line(p.right(both)), short="Table A.6")


def blind(say):
    """Repair-32B: the reading was sealed before a reward was opened"""
    r, sealed = npz(HERE / "repair32.npz"), npz(SEALED / "reading.npz")
    assert np.array_equal(r["number"], sealed["number"])
    far = np.full(204 * 512, np.nan)  # the same program with the checkpoints of another part of the run
    for file in sorted(SEALED.glob("pay_*.npz")):
        z = npz(file)
        far[z["num"]] = z["far0_ps"]
    step, prompt, reading, guess = r["step"], r["prompt"], sealed["p_right"].astype(float), r["text_best"]
    ended = (step > 0) & (step <= 179) & ~r["cut_off"]
    p, late = (Pairs(r["reward"], prompt, ended & np.isfinite(reading) & (step >= s)) for s in (1, 20))
    text, text_late = (Pairs(r["reward"], prompt, ended & np.isfinite(guess) & (step >= s)) for s in (1, 20))
    say("Table 14", "Repair-32B, steps 20 to 179, pairs", "22,739", count(late.n), short="3, Table A.5")
    say("Table 14", "  weights, read blind", "97.3% (96.9–97.6)", late.line(late.right(reading)), short="3, Table A.5")
    say("Table 14", "  guess from the text", "86.9% (86.1–87.6)", text_late.line(text_late.right(guess)), short="Table A.5")
    say("Table 14", "Repair-32B, all 179 steps, pairs", "26,635", count(p.n), short="Table A.5")
    say("Table 14", "  weights, read blind", "94.4% (93.8–95.0)", p.line(p.right(reading)), short="3, Tables 1 and A.5")
    say("Table 14", "  guess from the text", "87.3% (86.7–88.0)", text.line(text.right(guess)), short="3, Tables 1 and A.5")
    here = f"{late.error(reading)} and {text_late.error(guess)}"
    say("5.1", "standard errors from step 20 on, weights and text", "0.2 and 0.4", here, short="F.1")
    early = lambda q, v: percent(q.right(v)[step[q.better] < 20].mean(), 0)
    say("5.1", "steps 1 to 19, weights and text", "77%, 90%", f"{early(p, reading)}, {early(text, guess)}", short="F.1")
    share = lambda q, v: percent(q.right(v).mean())
    say("5.1", "the method of Section 3 alone, from step 20 on", "96.6%", share(late, sealed["raw"]), short="E, F.1")
    say("5.1", "with checkpoints from another part of the run", "50.0%", share(late, far[r["number"]]), short="3, F.1")
    here = ", ".join(share(text_late, r[source]) for source in ("text_others", "text_none"))
    say("5.1", "text, without the rewards of this run, without any reward", "81.4%, 70.1%", here, short="F.1")
    say("Table 14", "text, without the two other Repair runs", "84.7%", share(text_late, r["text_half"]), short="Table A.5")
    drawn = np.isin(prompt, prompt[p.better]) & ended & np.isfinite(reading) & np.isfinite(guess)
    say("Fig. 13", "responses drawn, with a guess from the text", "22,221", count(drawn.sum()))
    disagree(say, "Repair-32B, steps 20 to 179", late, guess, reading)
    trained_on_or_not(say, r, sealed["state"])
    return text_late.right(guess).mean(), late.right(reading).mean()


def trained_on_or_not(say, r, state):
    step = r["step"]
    verdict = np.where((step > 0) & (step <= 179), state, 9)  # 0 open, 1 trained on, 2 not, 3 cut off and not trained on
    trained = ~r["cut_off"] & (r["sevenths"] != 0)  # the advantage is zero if all eight responses scored the same
    decided = (verdict == 1) | (verdict == 2)
    right, cut = decided & ((verdict == 1) == trained), verdict == 3
    here = f"{count(decided.sum())} of {count((verdict <= 2).sum())}"
    say("5.1", "ended by themselves: settled of all", "59,672 of 63,824", here, short="E")
    say("5.1", "  of these verdicts are right", "59,664", count(right.sum()), short="E")
    here = f"{count((cut & ~trained).sum())} of {count(cut.sum())}"
    say("5.1", "named as cut off and not trained on: right", "27,816 of 27,816", here, short="E")
    here = f"{count(len(step))}, {count((step > 0).sum())}, {count((step == 0).sum())}"
    say("C", "responses in the log, used in a step, never used", "101,076, 92,672, 8,404", here, short="F")
    batches = [len(np.unique(r["number"][step == s] // 512)) for s in range(1, 182)]  # 512 running numbers are one batch
    say("C", "steps that needed a second batch", "22", str(sum(n > 1 for n in batches)), short="F")


def first_run(say):
    r = npz(HERE / "repair30_first.npz")
    prompt, taught = r["step"].astype(int) * 1000 + r["prompt"], (r["trained"] > 0) & (r["step"] > 10)
    p = Pairs(r["reward"], prompt, taught & (r["logged"] == 8))
    text = Pairs(r["reward"], prompt, taught & np.isfinite(r["text"]))
    wide = Pairs(r["reward"], prompt, taught & (r["logged"] == 8) & np.isfinite(r["reading_20"]))
    say("Table 14", "Repair-30B, first run, pairs", "42,008", count(p.n), short="3, Table A.5")
    say("Table 14", "  weights", "93.6% (93.2–94.0)", p.line(p.right(r["reading"])), short="Tables 1 and A.5")
    say("Table 14", "  guess from the text", "86.7% (86.1–87.3)", text.line(text.right(r["text"])), short="Tables 1 and A.5")
    say("Table 13", "  weights, with the direction of full.py", "93.7%", percent(p.right(r["reading_b"]).mean()), short="Table A.4")
    say("B", "responses with an empty mask", "21%", percent((r["trained"] == 0)[r["step"] > 10].mean(), 0), short="E")
    say("5.2", "checkpoints 10,240 responses apart, pairs", "35,591", count(wide.n), short="F.2")
    here = f"{percent(wide.right(r['reading_20']).mean())} ({wide.error(r['reading_20'])})"
    say("5.2", "  weights (standard error)", "92.4% (0.2)", here, short="3, F.2")
    disagree(say, "Repair-30B, first run", text, r["text"], r["reading_b"])
    before = -r["step"].astype(int) % 10  # a checkpoint after every tenth step
    last, second, *others = [p.right(r["reading"])[before[p.better] == k].mean() for k in range(10)]
    here = "{}, {}, {} to {}".format(*(percent(v, 0) for v in (last, second, min(others), max(others))))
    say("5.5", "last step before a checkpoint, one step earlier, before that", "79%, 91%, 94% to 96%", here)
    return text.right(r["text"]).mean(), p.right(r["reading"]).mean()


def imitation(say):
    r = npz(HERE / "imitation.npz")
    p = Pairs(r["reward"], r["update"].astype(int) * 1000 + r["prompt"], (r["trained"] > 0) & (r["logged"] == 8))
    say("Table 14", "imitation of Repair-30B, pairs", "40,573", count(p.n), short="Table A.5")
    say("Table 14", "  weights", "51.6% (50.8–52.4)", p.line(p.right(r["reading"])), short="3, Table A.5")
    say("5.2", "  its standard error", "0.4", p.error(r["reading"]), short="F.2")


def second_run(say):
    r = npz(HERE / "repair30_second.npz")
    prompt, both = r["step"].astype(int) * 1000 + r["prompt"], np.isfinite(r["reading"]) & np.isfinite(r["text"])
    successes, line = np.bincount(prompt, r["reward"])[prompt], "Tables 1 and A.5"
    p, all_ = (Pairs(r["reward"], prompt, q & (r["trained"] > 0)) for q in (both, np.isfinite(r["reading"])))
    say("Table 14", "Repair-30B, second run, pairs", "41,623", count(all_.n), short="Table A.5")
    say("Table 14", "  weights", "83.9% (83.1–84.7)", all_.line(all_.right(r["reading_first"])), short="Table A.5")
    say("Table 14", "  pairs with a guess from the text", "38,442", count(p.n), short="Table A.5")
    say("Table 14", "  guess from the text", "88.9% (88.4–89.5)", p.line(p.right(r["text"])), short="Table A.5")
    say("5.5", "  weights, the same pairs", "83.3%", percent(p.right(r["reading"]).mean()), short="F")
    say("C", "  weights, this second reading on all pairs", "83.4%", percent(all_.right(r["reading"]).mean()), short="F")
    for name, part, *paper in (
        ("trained on", successes <= 5, "29,840", "92.9% (92.4–93.4)", "87.9% (87.2–88.5)", "88%, 93%"),
        ("dropped", successes > 5, "8,602", "49.7% (47.9–51.6)", "92.6% (91.7–93.5)", "93%, 50%"),
    ):
        q = Pairs(r["reward"], prompt, both & part)
        say("Table 14", f"  prompts that were {name}, pairs", paper[0], count(q.n), short="Table A.5")
        say("Table 14", "    weights", paper[1], q.line(q.right(r["reading"])), short=line)
        say("Table 14", "    guess from the text", paper[2], q.line(q.right(r["text"])), short=line)
        here = ", ".join(percent(q.right(r[source]).mean(), 0) for source in ("text", "reading"))
        say("Fig. 2", "    right by the text, by the weights", paper[3], here, short="Fig. 2")
        disagree(say, f"Repair-30B, second run, prompts {name}", q, r["text"], r["reading"])
    s, right = successes[p.better], p.right(r["reading"])
    for k, paper in ((5, "87%"), (6, "50%"), (1, "99%")):
        say("5.5", f"weights, {k} success{'es' if k > 1 else ''} among eight", paper, percent(right[s == k].mean(), 0))
    ahead = [distance(r["reading"], r["reward"], prompt, both & (successes == k)) for k in (1, 5)]
    say("5.5", "a lone success moved the weights, against one of five", "2.8 times", f"{ahead[0] / ahead[1]:.1f} times")
    return p.right(r["text"]).mean(), all_.right(r["reading_first"]).mean()


def distance(reading, reward, prompt, keep):
    """how much higher the successes of a prompt are read than its failures, mean over prompts"""
    kinds, many = (keep & (reward == 1), keep & (reward == 0)), prompt.max() + 1
    seen = np.array([np.bincount(prompt[q], minlength=many) for q in kinds])
    total = np.array([np.bincount(prompt[q], reading[q], many) for q in kinds])[:, seen.all(0)]
    return -np.diff(total / seen[:, seen.all(0)], axis=0).mean()


def run(say, raw=False):
    text, weights = zip(blind(say), first_run(say), second_run(say))
    say("Fig. 14", "weights: Repair-32B and the two Repair-30B runs", "97%, 94%, 84%", ", ".join(percent(v, 0) for v in weights))
    say("5.5", "guess from the text in these three runs", "87% to 89%", f"{percent(min(text), 0)} to {percent(max(text), 0)}")
    imitation(say)
    full_weights_more.run(say, raw)
