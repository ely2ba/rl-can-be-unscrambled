"""A training step is missing, and hidden steps that can be checked.

From: data/lost_step. Its four run files say for every word of the model's list how many numbers of its row in the input
embedding differ between two neighboring checkpoints, and in which steps a trained response had the word in view. Every step is
hidden in turn, and the rows are asked which one is missing (programs/lost_step/hide_a_step.py, which also does it for a single
step). The other parts: lost_step_swaps.py (a wrong file in the gap), lost_step_fifty.py and lost_step_texts.py (the step that is
really lost), lost_step_files.py (names of opened files), lost_step_blind.py, lost_step_gaps.py (smaller gaps, false masks).
With --raw (three minutes) the logs are also renumbered after every hidden step, the dates of single rows start from the stored 16-bit
numbers, the best rival names its files anew, and the curves of false masks of one run are drawn anew."""

import numpy as np

from checks import lost_step_blind, lost_step_fifty, lost_step_files, lost_step_gaps, lost_step_swaps, lost_step_texts
from checks.base import count, percent
from programs.lost_step.hide_a_step import HIDDEN, Dates, Run, Words, bits, looks_complete

TITLE = "A lost step and 479 hidden ones"
PLACES = "Sections 1, 3.3, 4.1 and 4.2, Appendices A.3, E and F; short version: Sections 1 and 2, Appendices B, C and T"
REPAIR = ("first", "second", "repair32b")


def the_rule(say, runs):
    """a row must not move before a trained response has had its word in view"""
    tests = exceptions = intervals = 0
    for r in runs.values():
        for j in range(r.J):
            if r.name == "first" and j in (4, 5):  # steps 41 to 60, where the log is not complete
                continue
            waiting = (r.steps[j] == 0) & (r.first >= j)
            tests, exceptions, intervals = tests + waiting.sum(), exceptions + (waiting & (r.first == j)).sum(), intervals + 1
    say("4.1", "stretches between two checkpoints with a complete log", "49", count(intervals), short="2")
    say("4.1", "rows tested there, in millions", "5.1 million", f"{tests / 1e6:.1f} million", short="2")
    say("4.1", "exceptions: rows that moved without a trained text", "0", count(exceptions), short="2")
    r = runs["first"]
    text = bits(r.z["text"], 61)[1:].any(0)  # in any text of the log up to step 60, trained or not
    lost, moved = r.unexplained, r.first < 6
    say("4.1", "rows around step 50 that no trained text explains", "181", count(lost.sum()), short="1")
    word = Words()
    spare = np.diff(word.at.astype(int)) == 0  # rows that belong to no word; they never move
    what = f"rows whose word is in no text up to step 60 ({(spare & ~text).sum()} of them have no word)"
    say("4.1", what, "88,150", count((~text).sum()), short="1")
    say("1", "of these, rows that stayed the same to the last bit", "88,100", count((~text & ~moved).sum()), short="1")
    say("4.1", "of these, rows that moved", "50", count((~text & moved).sum()), short="1")
    say("4.1", "of these 50, rows among the 181", "50", count((~text & moved & lost).sum()), short="1")
    say("4.1", "words of the 181 that do occur, but only untrained", "131", count((lost & text).sum()))
    say("4.1", "first checkpoint at which the row of 'painstaking' had moved", "50", count(r.ends[r.first[word.number(" painstaking")]]))


def one_response(say, runs):
    """rows of words that a single response had in view up to the checkpoint after its step; every prompt has eight responses"""
    for name, section in (("first", "3.3"), ("second", "3.3")):
        r, z = runs[name], runs[name].z
        word, step, response = z["alone_word"], z["alone_step"].astype(int), z["alone_response"].astype(int)
        full = (z["prompt"][step] == z["prompt"][step, response][:, None]).sum(1) == 8
        trained = np.unpackbits(z["trained"], axis=1)[step, response] > 0
        moved = r.changed[(step - 1) // 10, word] > 0
        not_used = full & ~trained
        paper = {"first": ("10,607", "8", "8,368", "496"), "second": ("19,152", "0", "2,042", "0")}[name]
        say(section, f"{name} run: rows of untrained responses", paper[0], count(not_used.sum()), short="C")
        say(section, f"{name} run: of these moved", paper[1], count((not_used & moved).sum()), short="C")
        say("A.3", f"{name} run: rows of trained responses", paper[2], count((full & trained).sum()), short="C")
        say("A.3", f"{name} run: of these unchanged", paper[3], count((full & trained & ~moved).sum()), short="C")
        if name == "first":
            say("3.3", "the same as a share", "6%", percent((~moved)[full & trained].mean(), 0), short="2")
            odd = not_used & moved
            between = r.unexplained[word] & (r.first[word] == 4)  # first moved between the checkpoints of steps 40 and 50
            say("3.3", "of the eight, rows of the lost step", "8", count((odd & between).sum()), short="C")
            say("A.3", "of the eight, moved before their logged response", "4", count((odd & between & (step > 50)).sum()), short="C")
            reach = ((step > 40) & (step <= 50)) | ((step > 50) & np.isin(r.first[word], (4, 5)))
            say("A.3", "outside the reach of step 50: moved", "0", count((odd & ~reach).sum()), short="C")
            say("A.3", "outside the reach of step 50: rows", "10,161", count((not_used & ~reach).sum()), short="C")


def hidden_steps(say, runs):
    steps = {k: list(HIDDEN[k]) for k in REPAIR}
    noticed = {k: runs[k].noticed(runs[k].steps, runs[k].sum) for k in REPAIR}
    say("4.2", "hidden steps, Repair-30B runs", "300", count(len(steps["first"]) + len(steps["second"])), short="B")
    say("4.2", "hidden steps, Repair-32B", "179", count(len(steps["repair32b"])), short="B")
    say("4.2", "logged steps next to the real gap, not hidden", "29", count(199 - len(steps["first"])), short="2")
    say("4.2", "hidden steps that the weights noticed", "479", count(sum((noticed[k][steps[k]] > 0).sum() for k in REPAIR)), short="2")
    new = min(new_words(runs[k])[steps[k]].min() for k in REPAIR)
    say("4.2", "words of a step that are new to the training, at least", "5", count(new), short="2")
    tested = found = 0
    for k in REPAIR:  # the same with the texts of all responses, because the auditor does not know which were trained on
        r = runs[k]
        text = bits(r.z["text"])
        text = text[: {"first": 101, "second": 131, "repair32b": 180}[k]]
        many, sums = r.sights(text)
        if k == "first":
            gap = r.alarm(many)
            many[4:] += gap
            sums[4:] += 50 * gap
        s = [x for x in steps[k] if x < len(text)]
        tested, found = tested + len(s), found + (r.noticed(many, sums)[s] > 0).sum()
    say("4.2", "without a list of the trained responses: noticed", "371 of 379", f"{found} of {tested}", short="2")
    return steps


def new_words(r):
    """for every step: words in view of its trained responses and of no other trained response up to the next checkpoint"""
    out = np.zeros(r.ends[-1] + 1, int)
    for j in range(r.J):
        once = np.bincount(r.sum[j][r.steps[j] == 1], minlength=len(out))
        out[r.start[j] : r.ends[j] + 1] = once[r.start[j] : r.ends[j] + 1]
    return out


def the_dates(say, runs, steps, raw):
    place = lambda r, s: s - r.start[np.searchsorted(r.ends, s)] + 1  # 1 = the first step after a checkpoint
    exact = wrong = dated = first_reading = last_reading = 0
    off, sure = [], set()
    for k in REPAIR:
        dates = Dates(runs[k])
        for s in steps[k]:
            named, lead = dates.date(*dates.without(s))
            if named is not None:
                dated, exact = dated + 1, exact + (named == s)
                if named != s:
                    off.append((abs(named - s), place(runs[k], s)))
                    sure |= {s} if lead > 9.5 else set()
                    wrong += lead > 9.5
                if raw:
                    readings = looks_complete(dates, s)
                    first_reading, last_reading = first_reading + (readings[0] == s), last_reading + (readings[-1] == s)
    say("4.2", "hidden steps that can be dated", "449", count(dated), short="2")
    say("4.2", "dated to the step", "435", count(exact), short="2")
    say("4.2", "the same as a share", "97%", percent(exact / dated, 0), short="B")
    say("4.2", "named a neighboring step", "14", count(sum(d == 1 for d, _ in off)), short="2")
    say("4.2", "of these, among the first four steps after a checkpoint", "14", count(sum(p <= 4 for _, p in off)), short="B")
    say(
        "Fig. 12",
        "errors that seemed very sure, and their steps",
        "5: 11, 13, 40",
        f"{wrong}: {', '.join(map(str, sorted(sure)))}",
        short="B",
    )
    say("Fig. 12", "noticed, but without a second later checkpoint", "30", count(sum(map(len, steps.values())) - dated), short="B")
    if raw:
        say("E", "logs renumbered so that they look complete: first reading right", "311", count(first_reading), short="B")
        say("4.2", "after the program put the numbers back: right", "435", count(last_reading), short="B")


def imitation(say, r):
    dates, steps = Dates(r), list(HIDDEN["imitation"])
    say("4.2", "imitation run: hidden steps noticed", "199", count((r.noticed(r.steps, r.sum)[steps] > 0).sum()), short="2")
    named = [(s, dates.date(*dates.without(s))[0]) for s in steps]
    off = np.array([abs(s - n) for s, n in named if n is not None])
    say("4.2", "imitation run: dated to the step", "41 of 180", f"{(off == 0).sum()} of {len(off)}", short="2")
    say("4.2", "imitation run: the others are off by", "1 to 3", f"{off[off > 0].min()} to {off.max()}", short="B")


def run(say, raw=False):
    runs = {k: Run(k) for k in (*REPAIR, "imitation")}
    the_rule(say, {k: runs[k] for k in REPAIR})
    one_response(say, runs)
    the_dates(say, runs, hidden_steps(say, runs), raw)
    imitation(say, runs["imitation"])
    lost_step_swaps.run(say, runs)
    lost_step_fifty.run(say, runs, raw)
    lost_step_texts.run(say, runs)
    lost_step_files.run(say, runs, raw)
    lost_step_blind.run(say, runs)
    lost_step_gaps.run(say, raw)
