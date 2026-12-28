"""Where public logs and training differ: the logs of the 72 Contest-27B runs beside the trainer's own curves.

From: data/gaps/contest_runs.json (one row per run), runs/runs.json (the public repositories). Programs: programs/gaps."""

from checks.base import DATA, count, js

TITLE = "Public logs and the training they describe"
PLACES = "Section 8, Table 3 and Appendix U; short version: Section 1, Appendices A and S"
FIRST = ("rl32n", "rl75c", "rl", "rl32", "rl32f")  # the first set of 48 runs; the other 24 served the sealed test


def run(say, raw=False):
    runs = js(DATA / "gaps" / "contest_runs.json")
    first, second = ([r for r in runs if (r["set"] in FIRST) == k] for k in (True, False))
    differs = lambda group: [r for r in group if r["responses_with_another_reward"]]
    of = lambda group: f"{len(differs(group))} of {len(group)}"
    say("8", "runs in which the trained reward differs from the logged score", "54 of 72", of(runs), short="1, S")
    say("8", "of the first set", "35 of 48", of(first), short="S")
    say("8", "of the others", "19 of 24", of(second), short="S")
    other = [r for r in runs if not r["rule"].startswith("as logged")]
    say("8", "runs that follow another rule, but it changed no score", "3", count(len(other) - len(differs(runs))), short="S")
    left_out = [r for r in differs(first) if r["rule"].startswith("left out")]
    say("8", "of the 35: responses at the token limit were left out", "26", count(len(left_out)), short="1, S")
    say("8", "of the 35: trained on with -1", "9", count(len(differs(first)) - len(left_out)), short="1, S")
    shown = [r for r in differs(runs) if r["steps_that_fit_only_the_rule"]]
    say("8", "of the 54: the trainer's curves fit the rule and not the log in at least one step", "54", count(len(shown)), short="1, S")
    public = js(DATA.parent / "runs" / "runs.json")["runs"]
    names = sorted({r["name"] for r in public})
    say("Table 3", "groups of public runs", "9", count(len(names)), short="Table A.1")
    say("Table 3", "public runs of Contest-27B", "72", count(len({r["run"] for r in public if r["name"] == "Contest-27B"})), short="Table A.1")
