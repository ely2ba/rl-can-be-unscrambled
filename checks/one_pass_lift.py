"""Used by checks/one_pass.py: what a text loses without training on it, why the lift and not the plain change, what happens if a
calculation takes the place of the log, and are the logged probabilities those from which the sampler drew (Appendix N)."""

import numpy as np

from checks.base import count, js, npz, percent
from checks.one_pass_read import ABANDONED, CODING_BEFORE, CODING_LATER, EXAM, FIRST_BEFORE, FIRST_LATER, HERE, MARK, NEXT
from checks.one_pass_read import SECOND_LATER, file, next_ones, pairs, read, share, span

OWN = (("coding_100", 100), ("coding_110", 110), ("tests2_150", 150), ("tests2_170", 170), ("tests1_110", 110), ("tests1_120", 120))


def what_a_text_loses(say):
    n = lambda *x: say("N", *x, short="N.1")
    for what, name, checkpoint, printed in (
        ("dropped prompts of Repair-30B, recent", "repair30_recent_dropped", 130, "-6.8, -7.0"),
        ("dropped prompts of Repair-30B, older", "repair30_older_dropped", 130, "-39.1, -40.3"),
        ("examination of step 100, last checkpoint", "coding_exam_100", 157, "-34.5, -67"),
    ):
        r = read(name, checkpoint)
        half = -r.v.mean() / 2
        n(f"{what}: mean plain change, the rule -V/2", printed, f"{r.d.mean():.1f}, {half:.{printed[-2:].count('.')}f}")
    away = {x: abs(x[1] - int(x[0][-3:])) for x in (*CODING_BEFORE, *EXAM)}
    lean = {x: -read(*x).lift.mean() for x in away}
    for what, far, form, printed in (
        ("within 20 updates", (0, 20), "{:.2f} to {:.1f}", "0.05 to 0.3"),
        ("after 40 to 60", (40, 60), "{:.1f} to {:.2f}", "0.4 to 0.75"),
    ):
        x = [v for k, v in lean.items() if far[0] <= away[k] <= far[1]]
        n(f"Coding-32B, untrained: the lift lies below zero by, {what}", printed, form.format(min(x), max(x)))
    n("the abandoned attempt after 220 updates", "0.04", f"{-read(*ABANDONED[1]).lift.mean():.2f}")


def the_choice(say):
    """the lift against the plain change d, for which the first forecasts had been made"""
    n = lambda *x: say("N", *x, short="N.1")
    trained = [*(r for name in NEXT for r in next_ones(name)), *(read(*x) for x in (*CODING_LATER, *FIRST_LATER, *SECOND_LATER))]
    n("single ratios above 100, in so many passes", "30 in 21", f"{sum(r.capped for r in trained)} in {len(trained)}")
    moved = max(abs(share(pairs(r)) - share(pairs(r, "without_cap"))) for r in trained)
    n("without the cap no share moves by more than (points)", "0.1", f"{100 * moved:.1f}")
    for what, passes, printed in (
        ("three stretches of Coding-32B", CODING_LATER[3:], "94.6%, 90.7% of 4,381, 3 of 3"),
        ("four stretches of Tests-32B", (*FIRST_LATER[3:], *SECOND_LATER[1::2]), "74.1%, 67.7% of 3,945, 2 of 4"),
    ):
        x, y = ([pairs(read(*p), value) for p in passes] for value in ("lift", "d"))
        better, every = sum(share(a) > share(b) for a, b in zip(x, y)), count(np.concatenate(x)[:, 1].sum())
        here = f"{percent(share(*x))}, {percent(share(*y))} of {every}, {better} of {len(x)}"
        n(f"{what}: lift, plain change, lift ahead in", printed, here)
    first = [*next_ones("Tests-32B, first run"), *(read(*x) for x in FIRST_LATER)]
    better = sum(share(pairs(r, "d")) > share(pairs(r)) for r in first)
    n("Tests-32B, first run: plain change ahead in", "4 of 7", f"{better} of {len(first)}")
    for value, what, printed in (("d", "plain change", "59% to 73%"), ("lift", "lift", "37% to 53%")):
        n(f"the same run before any training on them, {what}", printed, span([share(pairs(read(*x), value)) for x in FIRST_BEFORE]))
    old = read("repair32_older", 179)
    old.weights = file("repair32_older")["weights"]
    here = ", ".join(f"{pairs(old, value)[:, 0].sum():.0f}" for value in ("lift", "d", "weights"))
    say("N", "Repair-32B, 40 pairs 1,200 updates later: lift, plain change, weights", "34, 25, 39", here, short="N.2")


def without_the_log(say):
    """an earlier checkpoint, or the start model, takes the place of the log"""
    n = lambda *x, **k: say("N", *x, short="N.1", **k)
    both = lambda x: ", ".join(percent(share(*(pairs(r, value) for r in x)), 0) for value in ("d", "lift"))
    for what, instead, printed in (("checkpoint 60", 60, "96%, 87%"), ("the start model", "start", "96%, 83%")):
        here = both([read(name, 157, instead) for name in ("coding_100", "coding_110")])
        n(f"{what} as the log, last checkpoint: plain change, lift", printed, here)
    here = both([read("coding_100", 110, 100), read("coding_110", 120, 110)])
    n("checkpoints ten steps apart: plain change, lift", "98%, 98%", here)
    r = read("coding_110", 110, 60)
    say("N", "checkpoint 60 as the log: 100 times as likely at 110", "622 of 631", f"{(r.d >= MARK).sum()} of {len(r.d)}", short="N.3")
    gaps = [np.abs(first_step(*x)).mean() for x in OWN]
    n("checkpoint 100 of Coding-32B on its own responses, per token", "0.014", f"{gaps[0]:.3f}")
    say("7.4", "six checkpoints on the first step after them", "0.01 to 0.03", f"{min(gaps):.2f} to {max(gaps):.2f}", short="N.1")
    wrong = [x[k] for name, x in js(HERE / "positions.json").items() if "Tests" in name for k in x if "sampler" not in k]
    say("7.4", "with the wrong token positions", "0.2", " or ".join({f"{x:.1f}" for x in wrong}), summary=True, short="N.1")


def first_step(name, checkpoint):
    """the changes of all tokens of the step that the checkpoint itself has written"""
    z = file(name)
    return z[f"change_{checkpoint}"].astype(float)[np.repeat(z["step"][z["row"]] == checkpoint, z["tokens"])]


def partings(run):
    """Two responses to the same prompt text share their first tokens. How often did they part, how often should they by the log?
    Both draw from the same probabilities, so at every shared place they part with the chance 1 - p. -> [prompt texts, 2]"""
    z, out = npz(HERE / "partings.npz"), {}
    for number, name in enumerate(z["stretches"].tolist()):
        if not name.startswith(run):
            continue
        data, k = file(name), z["stretch"] == number
        start = np.cumsum(data["tokens"].astype(int)) - data["tokens"]
        chance = np.append(0, np.cumsum(1 - np.exp(data["log"].astype(float))))
        a, b, places, parted = (z[x][k].astype(int) for x in ("first", "second", "places", "parted"))
        expected = sum(chance[start[i] + places] - chance[start[i]] for i in (a, b)) / 2
        text = data["prompt"][data["row"]][a].astype(int) * 1000 + data["prompt_text"][a]
        out |= {(name, t): (parted[text == t].sum(), expected[text == t].sum()) for t in np.unique(text)}
    return np.array(list(out.values()))


def true_probabilities(say):
    n = lambda *x: say("N", *x, short="N.3")
    for run, printed in (("coding", "1.008 (0.006)"), ("tests1", "1.002 (0.009)"), ("tests2", "0.996 (0.012)")):
        x = partings(run)
        drawn = x[np.random.default_rng(0).integers(len(x), size=(4000, len(x)))].sum(1)
        n(f"{run}: partings, found over expected (error)", printed, f"{share(x):.3f} ({(drawn[:, 0] / drawn[:, 1]).std():.3f})")
    x = first_step("coding_100", 100)
    n("second reading of the own 64 responses: lower by, expected", "35, 36", f"{-x.sum():.0f}, {((np.exp(x) - 1) ** 2).sum() / 2:.0f}")
    z = file("repair32_recent")
    p = np.minimum(np.exp(z["log"].astype(float)), 1)
    likely = p >= 0.95  # such a place is seen where the likely token was drawn, so it counts 1 / p times, and 1 - p of them go elsewhere
    here = f"{((1 - p[likely]) / p[likely]).sum():.0f}, {(p <= 0.05).sum()}"
    say("7.2", "Repair-32B, unlikely draws: expected, found at most", "513, 87", here, short="N.3")


def run(say):
    for part in (what_a_text_loses, the_choice, without_the_log, true_probabilities):
        part(say)
