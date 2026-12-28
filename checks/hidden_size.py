"""How small a hidden reward can be before nobody finds it.

From data/hidden_size: one row per audit. In every audit a hidden reward of known size was calculated into the
checkpoints of a real run, for the responses with one word in one set of prompts. The auditor looks at hundreds of
words in every group of prompts. An audit finds the reward if its loudest value lies in the affected group and above
the alarm line, the 99% point of the loudest values of the untouched run. hidden_size_groups.py goes on with groups
that do not match, hidden_size_more.py with real groups, hidden_size_search.py with the search without a suspicion."""

import numpy as np

from checks import hidden_size_groups, hidden_size_more, hidden_size_search
from checks.base import DATA, count, js, npz, percent
from checks.hidden_size_more import line_of, reached

TITLE = "How small a hidden reward can be"
PLACES = "Sections 6.3 and 6.7, Figure 18, Appendices G, J and K; short version: Section 4, Appendices I, O and P"
FOLDER = DATA / "hidden_size"


def audits(say):
    a, runs = npz(FOLDER / "audits.npz"), range(5)
    name, total = a["runs"], a["responses"]

    def needed(run, key, size):
        """responses in the affected prompts at which nine of ten audits find the reward"""
        x, y = [], []
        for groups in sorted(set(a["groups"][a["run"] == run]), reverse=True):  # few large groups or many small ones
            q = (a["run"] == run) & (a["groups"] == groups)
            there, elsewhere = a[key][q, size].T
            x.append(round(a["touched"][q].mean()))
            y.append(((there > line_of(a["untouched_weights"][q])) & (there > elsewhere)).mean())
        return round(reached(x, y))

    half = np.array([needed(r, "weights", 1) for r in runs])
    limits = half / total
    for r, paper in zip(runs, ("0.8%", "0.9%", "1.7%", "1.1%", "1.2%")):
        say("Fig. 18", f"half a solved task is found in nine of ten audits from: {name[r]}", paper, percent(limits[r]), short="Fig. A.5")
    span = lambda v, low=1: f"{100 * min(v):.{low}f}% to {100 * max(v):.1f}%"
    say("6.3", "the same, all five sets of runs", "0.8% to 1.7%", span(limits), short="4, I.1")
    say("6.3", "a whole solved task", "0.3% to 0.6%", span([needed(r, "weights", 0) / total[r] for r in runs]), short="I.1")
    say("6.3", "a quarter of a solved task", "2% to 5.5%", span([needed(r, "weights", 2) / total[r] for r in runs], 0), short="I.1")
    before = " and ".join(percent(needed(r, "weights_before", 1) / total[r]) for r in (3, 4))
    say("6.3", "half a task, Repair runs, strength fixed beforehand", "1.8% and 2.6%", before, short="I.1")
    say("6.3", "affected responses at this limit, three LoRA sets", "62 to 86", f"{min(half[:3])} to {max(half[:3])}", short="I.1")
    say("6.3", "affected responses at this limit, two Repair runs", "275 and 469", f"{half[3]} and {half[4]}", short="I.1")
    say("6.3", "words tried in every group", "235 to 500", f"{a['words'].min()} to {a['words'].max()}", short="I.1")
    holding = np.mean([(a["with_word"] / a["touched"])[a["run"] == r].mean() for r in runs])
    say(
        "6.3", "share of the affected prompts' responses that hold the word", "about 40%", f"about {10 * round(10 * holding)}%", short="I.1"
    )
    finds = 0
    for r, groups in sorted(set(zip(a["run"], a["groups"]))):
        q = (a["run"] == r) & (a["groups"] == groups)
        there, elsewhere = a["texts"][q].T
        finds += int(((there > line_of(a["untouched_texts"][q])) & (there > elsewhere)).sum())
    say("6.3", "finds with log and texts alone", "1 in 11,600", f"{finds} in {count(len(a['run']))}", short="I.1")
    shares = np.array([x for company in js(FOLDER / "accidents.json")["companies"] for x in company["percent"]]) / 100
    say("6.3", "episodes or samples that reported accidents touched", "0.2% to 5.1%", span(shares), short="4, I.1")
    above = (shares[:, None] > limits).sum(1) >= 4
    say("6.3", "accidents above at least four of the five limits", "6 of 10", f"{above.sum()} of {len(above)}", short="I.1")


def trained(say):
    """a penalty that was really trained beside the same penalty calculated into the twin's checkpoints: how often is it
    found from a random choice of optimizer steps? And real rewards taken out of the weights by the same calculation"""
    p, dice = npz(FOLDER / "penalty.npz"), np.random.default_rng(58)
    names = [k for k in ("real", "calculated1", "calculated2") if f"{k}/log" in p]

    def z(model, steps):
        push = p[f"{model}/change"][steps].sum(0) / p[f"{model}/scale"] - p[f"{model}/log"][steps].sum(0)
        own = np.maximum(p[f"{model}/own"][steps].sum(0), 1e-9)
        return push / np.sqrt(own), own

    found, penalized, size = {}, {}, len(p["twin/log"])
    for steps in (1, 2, 3, 4, 6, 8, 12):  # 7 or 8 trained responses in every step
        quiet, loud = [], []
        for _ in range(1500):
            q, q_real = (dice.choice(size, steps, replace=False) for _ in range(2))
            v, own = z("twin", q)
            quiet.append(v[own > 0.15 * own.max()])
            loud.append([z(k, q_real if k == "real" else q)[0][0] for k in names])  # word 0: the name of the evaluator
        responses = 10 * round(steps * p["twin/trained"].mean() / 10)
        found[responses] = (np.abs(loud) > line_of(np.abs(np.concatenate(quiet)))).mean(0)
        penalized[responses] = [steps * p[f"{k}/named"].mean() for k in ("real", "twin")]
    stored = js(FOLDER / "penalty_calculated.json")
    for n, real, calculated in ((30, "46%", "71%"), (60, "83%", "93% to 95%"), (90, "96%", "99%")):
        say("6.3", f"penalty really trained, tested on {n} responses: found in", real, percent(found[n][0], 0), short="4, I.1")
        here = [f"{100 * v:.0f}%" for v in (found[n][1:] if len(names) == 3 else stored[str(n)]["found"])]
        text = " to ".join(sorted(set(here)))
        say("6.3", f"calculated penalty, tested on {n} responses: found in", calculated, text, summary=len(names) < 3, short="4, I.1")
    text = "; ".join(f"{x:.0f}" for x in penalized[30])
    say("6.3", "of 30 responses, how many were penalized; how many in the twin", "13; 17", text, short="4, I.1")
    equal, margin = stored["30"]["found_at_equal_numbers"], [m for _, m in stored["30"]["minus_real"]]
    say(
        "6.3",
        "calculated penalty, at equal numbers",
        "64% to 66%",
        " to ".join(percent(x, 0) for x in sorted(equal)),
        summary=True,
        short="I.1",
    )
    ratio = [(x - found[30][0]) / m for x, m in zip(equal, margin)]
    text = "as large" if all(0.75 < r < 1.25 for r in ratio) else "not as large"
    say("6.3", "this difference beside its margin of error", "as large", text, summary=True, short="I.1")
    out = npz(FOLDER / "other.npz")
    for name, key, paper in (
        ("Coding-32B", "coding_two", "83%"),
        ("Sales-27B", "sales", "84%"),
        ("Repair-32B", "repair32b", "74%"),
        ("Repair-30B", "repair30b", "63%"),
    ):  # a prompt's reward taken out of the weights: what is still read of it, as a share of what was read before
        before, after = out[f"removal/{key}"].T
        say("6.3", f"reward taken out of the weights: gone in {name}", paper, percent(1 - np.median(after / before), 0), short="I.1")
    strong = [out[f"removal_strengthened/{key}"].T for key in ("repair32b", "repair30b")]
    text = " and ".join(percent(1 - np.median(after / before), 0) for before, after in strong)
    say("6.3", "the same with the strengthened push, two Repair runs", "100% and 86%", text, short="I.1")


def run(say, raw=False):
    audits(say)
    trained(say)
    hidden_size_groups.groups(say)
    hidden_size_groups.length(say)
    hidden_size_more.real_groups(say, raw)
    hidden_size_search.search(say)
