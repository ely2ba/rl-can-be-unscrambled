"""What had a hidden step read? Names of files, commands and words in 80 steps (called by lost_step.py).

From: data/lost_step (opened_files.npz, commands.npz, names_80_steps.json, words_80_steps.npz, the run files). Every name of the
program and of its rivals is judged here again: had a trained response of the step opened this file? Only how many of the named
commands had been run is stored (star), because the table of all commands is not here."""

import numpy as np

from checks.base import DATA, count, js, npz, percent
from programs.lost_step.opened_files import Files
from programs.lost_step.rival_questions import Rival

HERE = DATA / "lost_step"


def names(say, files, steps, raw):
    """80 steps: what the program named from the weights, against the best programs that see only the rest of both logs"""
    t, rare = dict.fromkeys(("n", "w", "f", "q", "u", "rn", "rw", "rq", "ru", "cn", "cw", "text"), 0), 0.05
    lots, read, rival = [], {1: [], 2: []}, Rival() if raw else None
    for x in steps:
        i = files.at[x["run"], x["step"]]
        odd = [n for n in x["files"] if files.share(n, i) < rare]
        t["n"], t["w"] = t["n"] + len(x["files"]), t["w"] + files.right(x["files"], i)
        t["rn"], t["rw"] = t["rn"] + len(odd), t["rw"] + files.right(odd, i)
        t["f"], picks = t["f"] + files.right(x["forecast"], i), (x["questions"], x["questions_rare"])
        if raw:  # the picks of the rival made anew
            score, share = rival.score(x["run"], x["step"])
            picks = [[files.path[j] for j in rival.pick(score, share < b, n)] for b, n in ((2.0, len(x["files"])), (rare, len(odd)))]
        t["q"], t["rq"] = t["q"] + files.right(picks[0], i), t["rq"] + files.right(picks[1], i)
        t["u"] += int(files.open[files.usual(i, len(x["files"])), i].sum())
        t["ru"] += int(files.open[files.usual(i, len(odd), rare), i].sum())
        t["cn"], t["cw"], t["text"] = t["cn"] + x["commands_named"], t["cw"] + x["commands_right"], t["text"] + x["texts_named"]
        lots += x["random_words"]
        read[x["run"]].append(x["tokens_named_rightly"] / x["tokens_read"])
    say("Table 4", "files named by the weights", "778", count(t["n"]), short="B")
    say("Table 4", "of these opened by a trained response of the step", "750 (96%)", f"{t['w']} ({percent(t['w'] / t['n'], 0)})", short="B")
    say(
        "Table 4",
        "best program without the weights: a forecast from both logs",
        "706 (91%)",
        f"{t['f']} ({percent(t['f'] / t['n'], 0)})",
        short="B",
    )
    say("E", "a program that works out the questions, all files", "89%", percent(t["q"] / t["n"], 0), short="B")
    say("Table 4", "rare files named (opened in fewer than 5% of the other steps)", "543", count(t["rn"]), short="B")
    say("Table 4", "of these right", "520 (96%)", f"{t['rw']} ({percent(t['rw'] / t['rn'], 0)})", short="B")
    say(
        "Table 4",
        "rare files, the program that works out the questions",
        "374 (69%)",
        f"{t['rq']} ({percent(t['rq'] / t['rn'], 0)})",
        short="B",
    )
    say("4.2", "rare files, always the most usual ones of this kind", "3%", percent(t["ru"] / t["rn"], 0), short="B")
    say("Table 4", "commands named by the weights", "406", count(t["cn"]), short="B")
    say("Table 4", "of these run in the step", "173 (43%)", f"{t['cw']} ({percent(t['cw'] / t['cn'], 0)})", summary=True, short="B")
    usual, near = usual_commands(files, steps)
    say("E", "commands, always the most usual ones", "88%", percent(usual / t["cn"], 0), short="B")
    say(
        "Table 4",
        "commands, best program without the weights: those of the 20 nearest steps",
        "379 (93%)",
        f"{max(usual, near)} ({percent(max(usual, near) / t['cn'], 0)})",
        short="B",
    )
    say(
        "Table 4",
        "hidden steps asked for names; of these next to the gap",
        "80; 1",
        f"{len(steps)}; {sum(x['run'] == 1 and 31 <= x['step'] <= 60 for x in steps)}",
    )
    say("E", "texts named per step", "15", f"{t['text'] / len(steps):.0f}", short="B")
    say("E", "the same if random words take the place of those that moved", "2", f"{len(lots) / len(steps):.0f}", short="B")
    say("E", "in how many of these do the words fit", "0", count(sum(fit for fit, _ in lots)), short="B")
    say("E", "opened in the step by accident: one in", "8", f"{len(lots) / sum(by_chance for _, by_chance in lots):.0f}", short="B")
    for run, paper in ((1, "3.2%"), (2, "8.4%")):
        say("4.2", f"rightly named texts, share of all that was read, run {run}", paper, percent(np.mean(read[run])), short="B")
    say("4.2", "the same, largest step", "19%", percent(max(read[1] + read[2]), 0), short="B")


def usual_commands(files, steps):
    """right answers of two programs: the commands that most other steps of the run had run, and those of the 20 nearest steps"""
    ran, right = npz(HERE / "commands.npz")["viewers"].astype(int), [0, 0]
    for x in steps:
        i = files.at[x["run"], x["step"]]
        others = np.flatnonzero((files.run == x["run"]) & (np.arange(len(files.run)) != i))
        near = others[np.argsort(np.abs(files.number[others] - x["step"]), kind="stable")[:20]]
        many, seen, close = ran[:, others].sum(1), (ran[:, others] > 0).sum(1), (ran[:, near] > 0).sum(1)
        for k, order in enumerate((np.lexsort((-many, -seen)), np.lexsort((-many, -seen, -close)))):
            right[k] += int((ran[order[: x["commands_named"]], i] > 0).sum())
    return right


def named_words(say, runs, steps):
    z, kept = npz(HERE / "words_80_steps.npz"), np.unpackbits(runs["first"].z["kept"]).astype(bool)
    named = right = rival = 0
    for k, x in enumerate(steps):
        view = runs["first" if x["run"] == 1 else "second"].view
        others = [s for s in range(1, len(view)) if s != x["step"] and (x["run"], s) != (1, 50)]
        words = z["named"][z["named_at"][k] : z["named_at"][k + 1]]
        words = words[kept[words]]
        words = words[view[np.ix_(others, words)].mean(0) < 0.05]
        named, right = named + len(words), right + view[x["step"], words].sum()
        rival += view[x["step"], z["rival"][z["rival_at"][k] : z["rival_at"][k + 1]]].sum()
    say("Table 4", "rare words named", "20,447", count(named), short="B")
    say(
        "Table 4",
        "of these in view of a trained response of the step",
        "20,381 (99.7%)",
        f"{count(right)} ({percent(right / named)})",
        short="B",
    )
    say(
        "Table 4", "rare words, best program without the weights", "6,629 (32%)", f"{count(rival)} ({percent(rival / named, 0)})", short="B"
    )
    wrote, up, above = z["own_written"], z["own_said_up"], z["own_above_average"]
    say("Table 4", "words that the weights took for the model's own", "1,715", count(len(wrote)), short="B")
    say("Table 4", "of these really written", "1,033", count(wrote.sum()), short="B")
    n = wrote.sum()
    ok = (wrote & (up == above)).sum()
    say("Table 4", "above or below average, by the weights", "915 (89%)", f"{ok} ({percent(ok / n, 0)})", short="B")
    say(
        "Table 4",
        "above or below average, always 'above'",
        "580 (56%)",
        f"{(wrote & above).sum()} ({percent((wrote & above).sum() / n, 0)})",
        short="B",
    )


def run(say, runs, raw):
    files = Files()
    steps = js(HERE / "names_80_steps.json")
    names(say, files, steps, raw)
    named_words(say, runs, steps)
