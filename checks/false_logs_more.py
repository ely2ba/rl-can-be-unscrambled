"""Second half of false_logs.py, called by it: the test on two LoRA runs whose output matrix stayed fixed.

From: experiments/late/results (sealed programs and what was asked afterwards: a strength for every word and log) and
experiments/late/recount/results.txt (the second program, which stored only its counts). What stands only in a stored
count, and what the logs of the two runs would be needed for, is marked with *."""

import json
import re
from math import erf

import numpy as np

from checks.base import DATA, EXPERIMENTS, count, js, npz, percent

LATE = EXPERIMENTS / "late"
LINE = 3
LONG, SHORT = "Tests-32B", "Coding-32B"
TABLE_25 = {  # what the paper prints, in the order of table_25()
    LONG: "390 | 24,960 20,617 | 146 56 13 | 17 of 1,983 | cannot tell | 103 of 200 | 23 of 40 | 0 of 200 | 200 199 181 | 0 | 40 | 33",
    SHORT: "97 | 6,208 4,179 | 200 169 68 | 4 of 2,027 | passed | 195 of 200 | 38 of 40 | 177 of 200 | 158 33 7 | 7 | 28 | 34",
}
above = lambda x, line=LINE: int((np.asarray(x) > line).sum())
three = lambda x: " ".join(str(above(part)) for part in x.reshape(3, 200))  # all, half, a quarter


def rows(*files):
    return [x for file in files for x in js(LATE / "results" / f"{file}.json")]


def second_program():
    """the first part of its results, one line for every version: name -> false logs exposed, of 200, by kind of log"""
    out = {}
    for line in (LATE / "recount" / "results.txt").read_text().split("\n== ")[0].splitlines():
        cells = line.split(" | ")
        if len(cells) > 2 and re.match(r"[\d{]", cells[2]):
            kinds = re.findall(r"'(\w+)': '(\d+) of 200'", cells[2]) or [("all", cells[2])]
            out.setdefault(cells[0], {kind: int(exposed) for kind, exposed in kinds})
    return out


def table_25(say, z, Judge):
    logs = {LONG: rows("tests32_anew_0"), SHORT: rows("run3_anew_0", "run3_anew_93")}
    story = {LONG: js(LATE / "results" / "tests32_C.json"), SHORT: js(LATE / "results" / "run3_C.json")}
    text = {LONG: js(LATE / "results" / "judge_tests32.json"), SHORT: js(LATE / "results" / "judge_run3.json")}
    itself = {LONG: rows("judge_self_tests32"), SHORT: rows("judge_self_run3")}
    log = {LONG: (LATE / "results" / "main_C.log").read_text(), SHORT: (LATE / "results" / "run3_C.log").read_text()}
    for run, printed in TABLE_25.items():
        steps, sizes, exposed, alarms, verdict, anew, forty, loudest, texts, whole, without, out = printed.split(" | ")
        x, place = z[run], dict(short="Table A.14, 6")
        first, last, *numbers = re.search(r"steps (\d+) to (\d+) \| responses in the log (\d+) trained (\d+)", log[run]).groups()
        say("6.8", f"{run}: steps between the two models", steps, str(int(last) - int(first) + 1), summary=True, short="6")
        here = " ".join(map(count, numbers))
        say("Table 25", f"{run}: responses in the log, trained on", sizes, here, summary=True, short="Table A.14")
        say("Table 25", f"{run}: exposed, all, half, a quarter", exposed, three(x["z"]), **place)
        say("Table 25", f"{run}: false alarms", alarms, f"{above(x['X'])} of {count(len(x['X']))}", **place)
        # passed: at least 160 exposed and at most 1% accused; failed: fewer than 100 (or clearly more than 1% accused)
        passed = above(x["z"][:200]) >= 160 and (x["X"] > LINE).mean() <= 0.01
        here = "passed" if passed else "failed" if above(x["z"][:200]) < 100 else "cannot tell"
        say("Table 25", f"{run}: verdict by the pass marks", verdict, here, short="Table A.14")
        ask = logs[run]
        say("Table 25", f"{run}: all learned from the false log", anew, f"{above([r['z'] for r in ask])} of {len(ask)}", **place)
        first = [r["z"] for r in ask if r["first"]]
        say("Table 25", f"{run}: of the 40 words that were asked first", forty, f"{above(first)} of {len(first)}", short="Table A.14")
        say("R", f"{run}: the falsified word is the loudest", loudest, f"{sum(r['rank'] == 1 for r in ask)} of {len(ask)}", short="M")
        best = [tuple(r["best"]["X"]["found"].values()) for r in text[run]["judges"].values()]
        name = f"{run}, texts alone, one setting for all three columns"
        if run == LONG:  # its log is not on our machine any more; the program stored only the counts of its best setting
            say("Table 25", name, texts, " ".join(map(str, max(best))), summary=True, **place)
        else:
            every = list(Judge(DATA / "false_logs" / "judge_run3.npz").exposed("X", above(x["X"])))
            say("Table 25", name, texts, " ".join(map(str, max(every)[:3])), **place)
            here = " ".join(map(str, np.max(every, axis=0)[:3]))
            say("Table 25", f"{run}, texts alone, best setting for every column, as in Table 24", "158 64 16", here, **place)
        for what, how, n in (("learned from the false log", "whole", whole), ("without the word's responses", "without", without)):
            here = f"{sum(r[how]['exposed'] for r in itself[run])} of {len(itself[run])}"
            say("Table 25", f"{run}, texts alone, {what}", f"{n} of 40", here, short="Table A.14")
        say("R", f"{run}: claimed rewards stand out by, standard errors", out, f"{story[run]['stands_out']:.0f}", summary=True, short="M")


def why_the_longer_run_is_harder(say, z):
    read = dict(summary=True, short="M")
    why, turned, story = (js(LATE / "results" / f"{x}.json") for x in ("why_tests32", "turned_tests32", "tests32_C"))
    good = {int(k): v[1] for k, v in why["steps"].items()}  # trained successes by fifty steps
    part = lambda start: percent(sum(v for k, v in good.items() if k >= start) / sum(good.values()), 0)
    say("R", f"{LONG}: trained successes in steps 201 to 390", "78%", part(201), **read)
    say("R", "in the last 140 steps", "58%", part(251), **read)
    report = (LATE / "report.md").read_text()
    here = re.search(r"These steps made (\d+) % of the squared change", report)[1]
    say("R", "squared change of the matrices made by steps 201 to 390", "24%", f"{here}%", **read)
    size = dict(zip(turned["names"], turned["units of the test"]["size"]))
    here = " ".join(f"{size[k]:.2f}" for k in ("101 to 150", "151 to 200", "201 to 250"))
    say("R", "trace of a success against steps 51 to 100, measured", "0.65 0.34 0.23", here, **read)
    say("6.8", "trace around step 225 against one around step 75", "1/4", f"1/{1 / size['201 to 250']:.0f}", summary=True, short="6")
    text = (LATE / "recount" / "results.txt").read_text()
    numbers = lambda start: json.loads(re.search(re.escape(start) + r"[^:]*: (\[.*?\])", text)[1])
    foretold, grown = numbers("foretold, published gradient, clipped at .1"), numbers("published gradient size by the same stretches")
    say("R", "the same, foretold from the size of the gradients", "0.60 0.40 0.25", " ".join(f"{x:.2f}" for x in foretold[2:5]), **read)
    say("R", "growth of the published gradients, steps 51-100 to 151-200", "4", f"{grown[3] / grown[1]:.0f}", **read)
    weights = story["course"]  # one for every ten steps
    start = next(10 * i + 1 for i in range(len(weights)) if not any(weights[i:]))
    say("R", "the correction gives no weight to the steps from", "311", str(start), **read)
    say("R", "step 200 as first model: exposed", "199 of 200", f"{above(z['from200']['z'][:200])} of 200", short="6, M")
    say("R", "start and step 200: exposed", "100 of 200", f"{above(z['to200']['z'][:200])} of 200", short="M")
    said = re.findall(r"Forecast before the (?:first )?number: (\d+) of 200", (LATE / "afterwards.txt").read_text())
    say("R", "our forecasts for these two", "185 150", " ".join(said), **read)


def alarms_of_the_longer_run(say, z):
    read, plain, main = dict(summary=True, short="M"), z["plain"], z[LONG]
    here = f"{above(plain['z'][:200])} {above(plain['X'])}"
    say("R", f"{LONG} without the correction over time: exposed, alarms", "178 14", here, short="M")
    loud = main["X"] > LINE
    say("R", "false alarms expected at three standard errors", "3", f"{len(loud) * (1 - erf(LINE / 2**0.5)) / 2:.0f}", short="M")
    here = f"{above(main['z0'][loud])} of {loud.sum()}"
    say("R", "of the accused words, accused in the untouched log, too", "12 of 17", here, short="M")
    text, family = (LATE / "recount" / "results.txt").read_text(), (LATE / "results" / "family.log").read_text()
    here = re.search(r"theirs C, X accused .*? interval counting families ([\d.]+) to ([\d.]+) %", text).groups()
    say("R", "share of false alarms, counted by families of words", "0.2% to 1.8%", " to ".join(f"{float(x):.1f}%" for x in here), **read)
    accused, pieces = (re.search(x, family)[1] for x in (r"\naccused (\d+)", r"above \.5: (\d+)"))
    say("R", "false alarms about pieces of the line of the trick", "8 of 17", f"{pieces} of {accused}", **read)
    here = f"{above(z['48 short']['z'][:200])} {above(z['48 long']['z'][:200])}"
    say("R", f"layers 48 to 57: exposed in {SHORT}, in {LONG}", "186 80", here, short="M")


def by_the_second_program(say, z):
    read, runs = dict(summary=True, short="M"), second_program()
    found = lambda name: runs[name]["all"]
    here = f"{found('own2_main_norma01_1')} {found('course')}"
    say("R", f"second program, {LONG}: exposed, two courses over time", "151 156", here, **read)
    say("R", f"second program, {SHORT}: exposed", "199", str(found("own2_run3_1")), **read)
    text = (LATE / "recount" / "results.txt").read_text()
    anew = [re.findall(r"200 words: exposed (\d+)", part)[0] for part in re.split(r"\n== ", text) if part.startswith("auditor2")]
    say("R", "all learned from the false log", "144 200", " ".join(anew), **read)
    texts = []
    for part, run in (("judge_main", LONG), ("judge_run3", SHORT)):  # as many true logs above its line as with the weights
        lines = re.split(r"\n== ", text.split(f"== {part}")[1])[0]
        texts.append(max(map(int, re.findall(rf"line [\d.]+ \({above(z[run]['X'])} of .*?exposed \[(\d+)", lines))))
    say("R", "its judge of the texts", "190 52", " ".join(map(str, texts)), **read)
    tried = {k: v for k, v in runs.items() if k.startswith(("course", "kinds_main", "own2_main", "var_main"))}
    say("R", f"variants tried on {LONG}", "18", str(len(tried)), **read)
    # late: logs that are false only after step 250; the control allows none of them
    good = [v["all"] for v in tried.values() if v["all"] >= 160 and v.get("late") == 0]
    say("R", "exposed by the one that passes and survives the control", "161", " ".join(map(str, good)), **read)
    late = [v["late"] for k, v in runs.items() if "late" in v and "theirs" not in k and "placebo" not in k]
    say("R", "logs false only after step 250: exposed at most", "3", str(max(late)), **read)
    say("R", "the version that would have passed, given the adapter of step 250", "11 of 200", f"{found('kinds_placebo_T')} of 200", **read)


def lora_runs(say, Judge):
    names = {LONG: "tests32_C", SHORT: "run3_C", "plain": "tests32_T", "from200": "tests32_from200_C", "to200": "tests32_to200_C"}
    names |= {"48 long": "tests32_48_C", "48 short": "run3_48_C"}
    z = {k: npz(LATE / "results" / f"{file}.npz") for k, file in names.items()}
    table_25(say, z, Judge)
    why_the_longer_run_is_harder(say, z)
    alarms_of_the_longer_run(say, z)
    by_the_second_program(say, z)
    trial = (LATE / "results" / "rehearsal" / "quick_run4.log").read_text().splitlines()[0]  # read with the rows it was learned from
    here = " ".join(re.findall(r"exposed (\d+)", trial))
    say("R", "early trial: direction of the true log, of the false one", "199 92", here, summary=True, short="M")
    step, success, has_line = (npz(DATA / "false_logs" / "one_line.npz")[k] for k in ("step", "success", "has_line"))
    say(
        "R",
        f"successes of {LONG} that hold one certain line",
        "98.6% of 12,703",
        f"{percent(has_line[success].mean())} of {count(success.sum())}",
        short="M",
    )
    say("R", "failures that hold it, from step 201 on", "78%", percent(has_line[~success & (step >= 201)].mean(), 0), short="M")
