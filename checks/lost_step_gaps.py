"""How small a gap or a false mask shows (called by lost_step.py).

From: data/lost_step (small_gaps.npz, false_masks.json, coding_products.npz). The draws: programs/lost_step/small_gaps.py. The curves for
false masks are results of simulations; here they are only read and interpolated. With raw=True those of Coding-32B are made anew
(programs/lost_step/false_masks.py)."""

import numpy as np

from checks.base import DATA, count, js, percent
from programs.lost_step import false_masks, small_gaps

HERE = DATA / "lost_step"


def gaps(say):
    paper = {  # trained responses, one missing, 0.2%, 1%, 95% of draws from, their share, one prompt falsely excluded
        "first": ("20,254", "8.4%", "99.5%", "100%", "34 (0.17%)", "63%", "35", "59"),
        "second": ("8,133", "7.9%", "74%", "100%", "37 (0.46%)", "68%", "46", "60"),
        "repair32b": ("29,270", "5.2%", "96%", "100%", "59 (0.20%)", "55%", "66", "154"),
    }
    clean, accused, prompts, excluded, noticed, elsewhere = 0, 0, 0, [], 0, 0
    for run, printed in paper.items():
        log = small_gaps.Log(run)
        draws, n, whole = log.draws(), len(log.used), np.arange(len(log.trained))
        share = lambda s: draws["run", round(s * n), 200][0]
        from_ = [
            small_gaps.needed([(m, v[0]) for (k, m, t), v in draws.items() if k == kind and t == 400])
            for kind in ("run", "repository", "interval")
        ]
        noticed += sum(round(v[0] * k[2]) for k, v in draws.items() if k[0] == "interval")
        elsewhere += sum(v[1] for k, v in draws.items() if k[0] == "interval")
        falsely = np.isin(log.prompts, log.alone(log.views, log.prompt)).mean()
        two = round(0.002 * len(log.prompts))
        excluded.append((two, draws["falsely excluded", two, 200][0]))
        here = (
            count(n),
            percent(len(log.alone(log.texts, whole)) / n),
            percent(share(0.002), 1 if run == "first" else 0),
            percent(share(0.01), 0),
        )
        here += (f"{from_[0]:.0f} ({percent(from_[0] / n, 2)})", percent(falsely, 0), f"{from_[1]:.0f}", f"{from_[2]:.0f}")
        what = ("trained responses", "one missing", "0.2% missing", "1% missing", "95% of draws from", "one prompt falsely excluded")
        for w, a, b in zip((*what, "all from one repository", "all from one interval"), printed, here):
            say("Table 16", f"{run} run: {w}", a, b, short="T")
        alone, never = log.alone(log.texts, log.prompt), ~log.has  # never: prompts without any trained response
        if run == "first":
            say("Table 16", "first run: prompts wrongly accused", "19 of 3,241", f"{never[alone].sum()} of {count(never.sum())}", short="T")
        good = 4 if run == "first" else log.intervals  # intervals with a complete log; in the first run only up to step 40
        here = np.unique(log.prompt[log.interval < good])
        clean, prompts = clean + good, prompts + never[here].sum()
        accused += never[np.intersect1d(log.alone(log.texts, log.prompt, good), here)].sum()
        if run == "repair32b":
            part = [np.isin(np.unique(log.prompt[log.trained & (log.interval == j)]), alone).mean() for j in range(18)]
            say("F", "Repair-32B, first nine steps: a missing prompt is noticed", "89%", percent(part[0], 0), short="T")
            say(
                "F", "Repair-32B, last thirty steps", "5% to 9%", f"{percent(min(part[-3:]), 0)} to {percent(max(part[-3:]), 0)}", short="T"
            )
    say("F", "intervals of complete logs without one alarm", "35", count(clean), short="T")
    say("F", "upper 95% limit of the rate of false alarms", "8%", percent(1 - 0.05 ** (1 / clean), 0), short="T")
    right = "every draw" if not elsewhere else f"all but {elsewhere} of {count(noticed)}"
    say("F", "one interval: most such rows lie in the right one, whenever noticed", "all but 3 of 16,780", right, short="T")
    say(
        "Table 16",
        "0.2% of the prompts falsely excluded: prompts",
        "6, 6 and 10",
        "{}, {} and {}".format(*(m for m, _ in excluded)),
        short="T",
    )
    say("Table 16", "the same: noticed, of 600 draws", "600", count(sum(200 * v for _, v in excluded)), short="T")
    say("Table 16", "prompts rightly called excluded: accused", "0 of 14,401", f"{accused} of {count(prompts)}", short="T")


def masks(say, raw):
    z, coding = js(HERE / "false_masks.json"), false_masks.Coding()
    need = {(c["run"], c["claim"], c["false_for"]): false_masks.needed(c["curve"]) for c in z["curves"]}
    if raw:  # one of the four runs from the products of the pushes of its responses
        curves = coding.curves()
        need |= {
            ("Coding-32B", "reasoning masked", k): false_masks.needed(curves[w])
            for k, w in (("responses", "spread"), ("prompts", "random"))
        }
    paper = {"Coding-32B": "17; 30", "Sales-27B": "18; 16", "Repair-30B": "58; 79", "Repair-32B": "24; 36"}
    for run, printed in paper.items():
        a, b = (need[run, "reasoning masked", k] for k in ("responses", "prompts"))
        read_only = not (raw and run == "Coding-32B")
        say("F", f"{run}: single responses; responses of whole prompts", printed, f"{a:.0f}; {b:.0f}", summary=read_only, short="T")
    say(
        "F",
        "Repair-30B: all from one repository",
        "81",
        f"{need['Repair-30B', 'reasoning masked', 'environment']:.0f}",
        summary=True,
        short="T",
    )
    for runs, printed in ((("Repair-30B", "Repair-32B"), "20 to 52"), (("Sales-27B",), "43 to 47")):
        v = [x for (run, claim, _), x in need.items() if run in runs and claim == "only the last turn trained"]
        say(
            "F",
            f"only the last turn said to be trained, {', '.join(runs)}",
            printed,
            f"{min(v):.0f} to {max(v):.0f}",
            summary=True,
            short="T",
        )
    one = min(c["at_1_percent"] for c in z["curves"] if c["claim"] == "reasoning masked")
    say(
        "T",
        "a false claim about 1% of the responses is noticed in more than",
        "99%",
        f"{int(100 * min(one, 0.9999))}%",
        summary=True,
        short="T",
    )
    v = [x["sizes_from_the_log"] for x in z["sizes"] if x["claim"] == "reasoning masked"]
    say("F", "trained reasoning, if the doubtful words are not counted", "0.27 to 0.83", f"{min(v):.2f} to {max(v):.2f}", short="T")
    v = [(e["reading"], e["responses"]) for e in z["environments"] if e["run"] != "Coding-32B"]  # one reading per environment
    v = sorted(v + [(reading, many) for _, many, reading in coding.levels()])
    say(
        "F",
        "real environments with a reading from 0.83 to 1.31",
        "49 of 50",
        f"{sum(0.825 <= a < 1.315 for a, _ in v)} of {len(v)}",
        short="T",
    )
    say("F", "the last one: reading; responses", "0.63; 109", f"{v[0][0]:.2f}; {v[0][1]}", short="T")


def run(say, raw):
    gaps(say)
    masks(say, raw)
