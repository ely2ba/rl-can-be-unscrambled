"""Sixteen hidden steps, read blind by two analysts (called by lost_step.py).

From: data/lost_step/blind_16_steps.json (every name and its confidence as the analysts sealed them) and opened_files.npz. Which names
are right is counted here again: had a response that was trained on in the step opened this very file? as_sealed compares names,
confidences and verdicts with experiments/lost_step_blind. A star marks what only the sealed scoring program could decide, because it
needs the texts: which of the other names were on the screen in another way, exact commands, groups of words."""

import numpy as np

from checks.base import DATA, EXPERIMENTS, count, js, percent
from programs.lost_step.opened_files import Files

HERE, SEALED = DATA / "lost_step", EXPERIMENTS / "lost_step_blind"


def as_sealed(steps):
    """every name stands with its confidence in the sealed answers and with its verdict in the output of the scoring program"""
    scored = {(x["case"][-2:], x["text"]): x["verdict"] for x in js(SEALED / "sealed_result.json")["texts"]}
    for x in steps:
        answers = {}
        for y in js(next(SEALED.glob(f"analyst_*/case_{x['case']}.json")))["texts"]:
            answers[y["library"]] = max(y["confidence"], answers.get(y["library"], 0))
        for y in x["files"] + x["commands"]:
            assert answers[y["library"]] == y["confidence"], (x["case"], y)
            assert scored.pop((x["case"], y["library"])) == y["verdict"][0].upper(), (x["case"], y)
    assert not scored  # no name is missing


def files_named(say, runs, files, steps):
    n = dict.fromkeys(("sure", "right", "rare", "rare_right", "q", "rq", "u", "ru", "touched", "trained", "alone", "alone_right"), 0)
    own, hidden = files.z["own_script"], [files.at[x["run"], x["step"]] for x in steps]
    least, unlike, two = 99, [], {"both": np.zeros(3, int), "one": np.zeros(3, int)}
    for x, i in zip(steps, hidden):
        sure = [y["file"] for y in x["files"] if y["confidence"] >= 0.8]
        right = [f for f in sure if files.opened(f, i)]
        rare = [f for f in sure if files.common(f, x["run"], hidden) < 0.05]
        unlike += [y["verdict"] for y in x["files"] if y["confidence"] >= 0.8 and y["file"] not in right]
        rest = [j for j in np.flatnonzero(files.run == x["run"]) if j not in hidden]
        seen, usual = files.open[:, i] & ~own, lambda m, below=2.0: files.usual(i, m, below, rest, own, together=False)
        z = files.z
        touch = (z["step"] == i) & z["in_view"] & np.isin(z["path"], [files.id[f] for f in right])
        trained = np.unpackbits(runs["first" if x["run"] == 1 else "second"].z["trained"][x["step"]]).sum()
        for k, value in dict(
            sure=len(sure),
            right=len(right),
            rare=len(rare),
            rare_right=len(set(rare) & set(right)),
            q=files.right(x["rival"], i),
            rq=files.right(x["rival_rare"], i),
            u=seen[usual(len(sure))].sum(),
            ru=seen[usual(len(rare), 0.05)].sum(),
            touched=len(np.unique(z["response"][touch])),
            trained=trained,
            alone=len(x["program_alone"]),
            alone_right=sum(files.opened(f, i) for f in x["program_alone"]),
        ).items():
            n[k] += int(value)
        least = min(least, len(right))
        for k, y in x["two_programs"].items():
            two[k] += [len(y["named"]), sum(files.opened(f, i) for f in y["named"]), files.right(y["rival"], i)]
    share = lambda a, b: percent(n[a] / n[b], 0)
    say("4.2", "files named with a confidence of at least 80%", "267", count(n["sure"]), short="2")
    say("4.2", "of these opened by a response that was trained on in the step", "95%", share("right", "sure"), short="2")
    say("4.2", "right names in every step, at least", "4", count(least), short="B")
    say("4.2", "files that fewer than 5% of the other steps opened", "167", count(n["rare"]), short="B")
    say("4.2", "of these right", "93%", share("rare_right", "rare"), short="2")
    say("E", "their programs, before the lists were corrected by hand", "90%", share("alone_right", "alone"), short="B")
    here = f"{unlike.count('partly')}; {unlike.count('wrong')}"
    say("E", "not opened: on the screen in another way; wrong", "6; 8", here, summary=True, short="B")
    say("E", "a program without the weights on the 267 files", "85%", share("q", "sure"), short="2")
    say("4.2", "a program without the weights on the rare ones", "69%", share("rq", "rare"), short="2")
    say("E", "the most usual files", "70%", share("u", "sure"), short="B")
    say("E", "the most usual files of the rare kind", "8%", share("ru", "rare"), short="B")
    say(
        "4.2",
        "responses of a step that leave no trace of their own",
        "nine in ten",
        tenths(1 - n["touched"] / (512 * len(steps))),
        short="B",
    )
    say("E", "trained responses without anything to name with confidence", "two thirds", thirds(1 - n["touched"] / n["trained"]), short="B")
    a, b = two["both"], two["one"]
    say("4.2", "fifteen steps: files that both programs name, right", "151 of 160", f"{a[1]} of {a[0]}", short="B")
    say("4.2", "a program without the weights on as many files", "139", count(a[2]), short="B")
    lost = len(js(EXPERIMENTS / "lost_step" / "step50_prediction.json")["files_named_by_both_programs"])
    say("4.2", f"of the {lost} files of step 50, right by this rate", "13", f"{lost * a[1] / a[0]:.0f}", short="B")
    say("E", "files that only one program names, right", "132 of 161", f"{b[1]} of {b[0]}", short="B")
    say("E", "a program without the weights on as many files, at least as good", "yes", "yes" if b[2] >= b[1] else "no", short="B")


def the_rest(say, runs, steps):
    commands = [c["verdict"] == "right" for x in steps for c in x["commands"]]
    groups = [(g, x["run"]) for x in steps for g in x["word_groups"]]
    said = [(g["direction_right"], run) for g, run in groups if g["direction"] is not None]
    say("4.2", "exact commands right", "37 of 69", f"{sum(commands)} of {len(commands)}", summary=True, short="B")
    say("4.2", "groups of words whose direction the analysts stated", "3 of 17", f"{len(said)} of {len(groups)}", short="B")
    say(
        "E",
        "of these right; in the second run",
        "3; 2",
        f"{sum(a for a, _ in said)}; {sum(b == 2 for _, b in said)}",
        summary=True,
        short="B",
    )
    asked = {(x["run"], x["step"]) for x in js(HERE / "names_80_steps.json")}
    say("E", "blind steps that are also among the 80", "5", count(sum((x["run"], x["step"]) in asked for x in steps)), short="B")
    for name, paper in (("first", "300"), ("second", "450")):
        used = np.unpackbits(runs[name].z["trained"], axis=1)[:, :512].sum(1)
        about = 50 * round((512 - used[used > 0].mean()) / 50)
        say("E", f"{name} run: responses of a step that were not trained on, about", paper, count(about), short="B")


def tenths(x):
    return {9: "nine in ten", 8: "eight in ten"}.get(round(10 * x), f"{x:.2f}")


def thirds(x):
    return {2: "two thirds", 1: "one third"}.get(round(3 * x), f"{x:.2f}")


def run(say, runs):
    steps = js(HERE / "blind_16_steps.json")
    as_sealed(steps)
    files_named(say, runs, Files(), steps)
    the_rest(say, runs, steps)
