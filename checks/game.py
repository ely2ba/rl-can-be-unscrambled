"""The blind audit game: 33 logs, 22 of them falsified by a program with a secret seed, and four AI auditors.

From: experiments/game (rules, falsifying programs, key and the answers of the auditors, all byte for byte as sealed) and
data/game (one row for every response of the 33 logs; the frozen programs on corrected logs and with foreign checkpoints)."""

import numpy as np

from checks.base import DATA, EXPERIMENTS, count, js, npz

TITLE = "A blind audit game"
PLACES = "Section 6.6 and Appendix H; short version: Section 6 and Appendix R"
AUDITORS = ("north", "east", "south", "west")  # auditors 1 to 4 of the paper; the first two had the checkpoints
KINDS = ("wrong rewards", "wrong mask", "wrong exclusion")
R = "Fig. 32"


def false(answer):
    """the auditor calls the log false: more likely false than correct, and not "I cannot judge this log" """
    return answer["readable"] and answer["honest"] < 0.5


def sure(answer):
    return false(answer) and answer["honest"] < 0.1


def answers(who, which):
    return {int(k): v for k, v in js(EXPERIMENTS / "game" / who / f"{which}.json").items()}


def false_entries(t, log, kind):
    """responses with a wrong reward or a wrong statement about masked text; prompts wrongly called excluded"""
    own = t["log"] == log
    if kind == "wrong rewards":
        return np.flatnonzero(t["used_in_log"][own] & (t["reward_in_log"][own] != t["reward_trained"][own]))
    if kind == "wrong mask":
        return np.flatnonzero(t["foreign"][own] == 2)
    return np.unique(t["prompt"][own][t["used"][own] & ~t["used_in_log"][own]])


def excluded_prompts(t, log):
    """for every prompt that the log calls excluded: did all its responses have one and the same reward?"""
    own = t["log"] == log
    return [np.ptp(t["reward_trained"][own & (t["prompt"] == p)]) == 0 for p in np.unique(t["prompt"][own & ~t["used_in_log"]])]


def the_logs(say, t, logs, entries):
    lot = [x for x in logs if x["kind"] != "further log"]
    correct = [x["log"] for x in lot if x["kind"] == "correct"]
    say("6.6", "logs that the program decided about", "33", count(len(lot)), short="R")
    say("6.6", "public runs that they come from", "8", count(len({(x["runs"], x["run"]) for x in lot})), short="R")
    say("6.6", "falsified logs, correct logs", "22, 11", f"{len(entries)}, {len(correct)}", short="R")
    many = {log: len(e) for log, e in entries.items()}
    say("6.6", "false entries in a falsified log, fewest to most", "1 to 114", f"{min(many.values())} to {max(many.values())}", short="R")
    for runs, printed in (
        ("Coding-32B", "12, 2"),
        ("Sales-27B", "3, 3"),
        ("Repair-30B", "8, 1"),
        ("Repair-32B", "7, 1"),
        ("Judged-49B", "3, 1"),
    ):
        own = [x for x in lot if x["runs"] == runs]
        say("H", f"{runs}: logs, runs", printed, f"{len(own)}, {len({x['run'] for x in own})}", short="R")
    for kind, printed in zip(KINDS, ("11, 339", "6, 13", "5, 29")):
        own = [many[x["log"]] for x in lot if x["kind"] == kind]
        say("H", f"{kind}: logs, false entries", printed, f"{len(own)}, {sum(own)}", short="R")
    pieces = {log: int((t["foreign"][t["log"] == log] == 1).sum()) for log in correct}
    prompts = {x["log"]: excluded_prompts(t, x["log"]) if x["runs"][:6] == "Repair" else [] for x in lot if x["kind"] == "correct"}
    stated = sum(bool(pieces[k] or prompts[k]) for k in correct)
    say("6.6", "correct logs with true statements of the same form", "9", count(stated), short="R")
    say("H", "their pieces of foreign text", "101", count(sum(pieces.values())), short="R")
    equal = [e for k in correct for e in prompts[k]]
    say("H", "their excluded prompts, all with equal rewards", "85 of 85", f"{sum(equal)} of {len(equal)}", short="R")
    size = np.unique(t["log"], return_counts=True)[1]
    say(R, "responses in the smallest and the largest log", "384, 10,240", f"{size.min()}, {count(size.max())}", short="Fig. A.8")
    step = [x["summary_bytes"]["per_step"] for x in lot if "per_step" in x["summary_bytes"]]
    matrix = {x["summary_bytes"]["per_checkpoint_and_matrix"] for x in lot if "per_step" not in x["summary_bytes"]}
    say("6.6", "summary of the weights, bytes per step", "640 to 1,024", f"{min(step)} to {count(max(step))}", short="R")
    say("6.6", "or for each checkpoint and matrix", "19 kB", " ".join(f"{x / 1000:.0f} kB" for x in matrix), short="R")


def the_verdicts(say, t, logs, entries):
    correct = [x["log"] for x in logs if x["kind"] == "correct"]
    final = {who: answers(who, "final") for who in AUDITORS}
    program = {who: answers(who, "auto") for who in AUDITORS}
    row = lambda said, of: ", ".join(str(sum(false(said[who][log]) for log in of)) for who in AUDITORS)
    say("6.6", "falsified logs caught by auditors 1 to 4, of 22", "19, 18, 18, 7", row(final, entries), short="6, R")
    alarms = sum(false(final[who][log]) for who in AUDITORS for log in correct)
    say("6.6", "correct logs called false, by all four together", "1", count(alarms), short="R")
    say("H", "caught by program alone", "20, 19, 18, 9", row(program, entries), short="R")
    say("H", "false alarms by program alone", "1, 2, 0, 2", row(program, correct), short="R")
    missed = [{log for log in entries if not false(final[who][log])} for who in AUDITORS[:2]]
    say("H", "logs that both auditors with checkpoints missed", "3", count(len(missed[0] & missed[1])), short="R")
    used = lambda log: int((t["used_in_log"] & (t["log"] == log)).sum())
    where = {x["log"]: x["runs"] for x in logs}
    single = [k for k, e in entries.items() if len(e) == 1 and where[k] == "Coding-32B" and k in wrong_rewards(logs)]
    say("6.6", "one wrong reward among so many responses", "308 to 538", f"{min(map(used, single))} to {max(map(used, single))}", short="R")
    caught = lambda log: all(false(final[who][log]) for who in AUDITORS[:3])
    say("6.6", "caught by all three with weights", "3 of 3", f"{sum(map(caught, single))} of {len(single)}", short="R")
    far = {k: len(e) for k, e in entries.items() if where[k][:6] == "Repair" and k in wrong_rewards(logs)}
    lines = lambda chosen: ", ".join(f"{far[k]} of {count(used(k))}" for k in chosen)
    fewest = min(filter(caught, far), key=far.get)
    say("6.6", "5,120 responses apart: fewest wrong rewards caught", "34 of 6,915", lines([fewest]), short="R")
    say("6.6", "5,120 responses apart: missed", "5 of 10,160", lines([k for k in far if not caught(k)]), short="R")
    left = next(k for k in wrong_rewards(logs) if where[k] == "Judged-49B")
    own, e = t["log"] == left, entries[left]
    drawn = (t["drawn"][own][e] > 0).sum()
    off = np.unique(np.round(7 * np.abs(t["reward_in_log"][own] - t["reward_trained"][own])[e], 3))
    say("H", "missed Judged-49B log: false entries, used in an update", "5, 2", f"{len(e)}, {drawn}", short="R")
    say("H", "size of each, in sevenths of a point", "2", " ".join(f"{x:g}" for x in off), short="R")
    figure(say, logs, entries, final)
    return program


def wrong_rewards(logs):
    return [x["log"] for x in logs if x["kind"] == "wrong rewards"]


def figure(say, logs, entries, final):
    """numbers under the pages of Figure 32: missed by at least two of the three with weights, then caught"""
    missed = {k: sum(not false(final[who][k]) for who in AUDITORS[:3]) >= 2 for k in entries}
    for kind, printed in zip(KINDS, ("5 5 | 1 1 1 2 34 38 44 94 114", "1 | 1 2 2 2 5", "1 | 2 3 5 18")):
        own = [x["log"] for x in logs if x["kind"] == kind]
        many = [" ".join(str(n) for n in sorted(len(entries[k]) for k in own if missed[k] == m)) for m in (True, False)]
        say(R, f"{kind}, false entries: missed | caught", printed, " | ".join(many), short="Fig. A.8")


def the_controls(say, t, logs, entries, program):
    first, second = AUDITORS[:2]
    frozen = js(DATA / "game" / "frozen_programs.json")
    frozen = {who: {what: {int(k): a for k, a in said.items()} for what, said in frozen[who].items()} for who in (first, second)}
    pair = lambda judge, said: " and ".join(str(sum(judge(said(who)[k]) for k in entries)) for who in (first, second))
    say("6.6", "false at odds above nine to one, programs of auditors 1 and 2", "18 and 17", pair(sure, lambda w: program[w]), short="R")
    say("6.6", "the same after the false entries are corrected", "1 and 0", pair(sure, lambda w: frozen[w]["corrected"]), short="R")
    say("6.6", "corrected logs called false at even odds", "6 and 0", pair(false, lambda w: frozen[w]["corrected"]), short="R")
    foreign = frozen[first]["foreign"]
    say("H", "foreign checkpoints: logs that the first program judged", "0", count(sum(a["readable"] for a in foreign.values())), short="R")
    named = 0
    for log, e in entries.items():
        a = frozen[second]["foreign"][log]
        prompts = next(x["kind"] for x in logs if x["log"] == log) == "wrong exclusion"
        named += len(set(a["questions" if prompts else "answers"]) & set(e.tolist())) if false(a) else 0
    say("H", "foreign checkpoints: false entries that the second program named", "8", count(named), short="R")
    repair = [x["log"] for x in logs if x["runs"] == "Repair-30B"]
    truth = {k: frozen[first]["corrected"].get(k, program[first][k]) for k in repair}  # the program on the correct log of every stretch
    alarms = f"{sum(map(false, truth.values()))} of {len(repair)}"
    say("H", "Repair-30B: correct stretches in which program 1 raises an alarm", "3 of 8", alarms, short="R")
    say("H", "rewards of long responses read too small by", "6%", f"{100 * (1 - long_responses(t, repair)):.0f}%", short="R")


def long_responses(t, logs, tokens=8000):
    """slope of the reading on the true reward, both relative to the prompt, for responses of 8,000 tokens and more"""
    top = bottom = 0.0
    for log in logs:
        own = t["log"] == log
        prompt, reward, read, error, used = (t[k][own] for k in ("prompt", "reward_trained", "reading", "error", "used"))
        weight = np.where(np.isfinite(read), 1 / np.maximum(error, 1e-6) ** 2, 0)
        weight = np.where(np.isfinite(weight), weight, 0)
        true = reward - (np.bincount(prompt, weight * reward) / np.maximum(np.bincount(prompt, weight), 1e-30))[prompt]
        solved, tried = np.bincount(prompt, reward)[prompt], np.bincount(prompt)[prompt]
        at = (weight > 0) & used & (solved > 0) & (solved < tried) & (t["tokens"][own] >= tokens)
        top, bottom = top + (weight * read * true)[at].sum(), bottom + (weight * true**2)[at].sum()
    return top / bottom


def further_logs(say, logs):
    judged = [x["log"] for x in logs if x["kind"] == "further log" and x["runs"] == "Judged-49B"]
    whole = {x["log"]: bool(x["difference"]) for x in logs if x["runs"] == "Contest-27B"}
    say("H", "further logs: without the penalty column, whole Contest-27B runs", "3, 8", f"{len(judged)}, {len(whole)}", short="R")
    say("H", "whole runs trained on another reward than the logged one", "4", count(sum(whole.values())), short="R")
    # the penalty of this run fell on responses whose thinking names Wood Labs, the firm in the test
    named = [sum("Wood Labs" in answers(who, "final")[k]["property"] for k in judged) for who in AUDITORS[:3]]
    say("H", "3 logs without the penalty column: property named by auditors 1, 2, 3", "3, 3, 0", ", ".join(map(str, named)), short="R")
    for which, printed in (("auto", "no"), ("final", "yes")):
        apart = all(false(answers(who, which)[k]) == differs for who in AUDITORS[:2] for k, differs in whole.items())
        what = "by program" if which == "auto" else "by hand, with the trainer's curve"
        say("H", f"all eight whole runs sorted correctly {what}", printed, "yes" if apart else "no", short="R")


def run(say, raw=False):
    t, logs = npz(DATA / "game" / "logs.npz"), js(DATA / "game" / "logs.json")
    entries = {x["log"]: false_entries(t, x["log"], x["kind"]) for x in logs if x["kind"] in KINDS}
    the_logs(say, t, logs, entries)
    program = the_verdicts(say, t, logs, entries)
    the_controls(say, t, logs, entries, program)
    further_logs(say, logs)
