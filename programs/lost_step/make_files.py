"""Puts the working files on the names of files, the blind test and the uploads together into data/lost_step.

    WORK=... python make_files.py             all parts
    WORK=... python make_files.py blind       only this part (opened, names80, blind, uploads_and_masks)

Reads   WORK/names, blind, uploads, masks (README.md of this folder says which program writes them), and for the picks of the best
        rival (rival_questions.py) the files of data/lost_step that make_data.py and the part `opened` have written
Writes  opened_files.npz, commands.npz, names_80_steps.json, words_80_steps.npz, blind_16_steps.json, uploads.json and
        false_masks.json, coding_products.npz (data/lost_step/README.md)"""

import gzip
import json
import re

import numpy as np

from make_data import WORK, load, main, save, write
from rival_questions import Rival

IS_PATH = re.compile(r"[\w./+@~=,-]{1,200}")  # everything else in the list of paths is a piece of a command
jsons = lambda path: json.loads((WORK / path).read_text())
strings = lambda x: dict(text=np.frombuffer("\n".join(x).encode(), np.uint8))
BLIND = (
    "14:1:30 11:1:79 09:1:94 08:1:118 12:1:140 03:1:141 06:1:165 02:1:186 04:2:5 13:2:20 05:2:49 16:2:56 15:2:72 07:2:84 10:2:100 01:2:108"
)


def plain(path):
    """paths inside the sandboxes of the public runs, without the home folder of their user"""
    return "?" if not IS_PATH.fullmatch(path) else path.replace("/root/", "~/").replace("/tmp/", "(tmp)/")


def shown(name):
    """the file behind a name of the blind test: a path, or a command such as `cat <path>`; paths inside /testbed as in opened_files"""
    path = name.split(" ")[-1]
    return plain(path[9:] if path.startswith("/testbed/") else path)


def opened():
    """which response opened which file (names/opens.py), and how many trained responses ran each of the most common commands"""
    z, steps = load("names/opens.npz"), np.array(jsons("names/opens_steps.json"))
    paths = [plain(x) for x in jsons("names/paths.json")]
    names, kinds = gzip.open(WORK / "names/names.txt.gz", "rt").read().split("\n"), load("names/kinds.npz")
    own = {n[5:] for n, made, other in zip(names, kinds["made"], kinds["other"]) if n.startswith("file ") and made >= other and made > 0}
    save(
        "opened_files.npz",
        step_run=steps[:, 0].astype(np.int8),
        step_number=steps[:, 1].astype(np.int16),
        step=z["st"].astype(np.uint16),
        response=z["resp"].astype(np.uint16),
        path=z["path"].astype(np.uint16),
        in_view=z["vis"],
        shown=z["view"],
        long=z["n"] >= 30,
        own_script=np.array([x in own for x in jsons("names/paths.json")]),
        path_text=strings(paths)["text"],
    )
    t = load("names/table.npz")
    use = t["tr"] > 0
    step, name, many = t["st"][use].astype(int), t["nm"][use].astype(int), t["tr"][use].astype(int)
    first = steps[step, 0] == 1
    common = np.maximum(np.bincount(name[first], minlength=len(names)), np.bincount(name[~first], minlength=len(names))) >= 20
    common &= np.array([n.startswith("run ") for n in names])
    place = np.cumsum(common) - 1
    table = np.zeros((common.sum(), len(steps)), np.uint16)
    table[place[name[common[name]]], step[common[name]]] = many[common[name]]
    texts_ = [n[4:].replace("/root/", "~/").replace("/tmp/", "(tmp)/") for n, c in zip(names, common) if c]
    save("commands.npz", viewers=table, text=strings(texts_)["text"])


def names80():
    """80 hidden steps: what the program named (find_and_name.py), what programs without the weights named (forecast.py,
    rival_words.py, rival_questions.py), what the program named if random words took the place of those that had moved"""
    forecast = {(o["run"], o["step"]): o for o in jsons("names/forecast.json")}
    judged = {(o["run"], o["step"]): o for f in ("test", "second1", "second2") for o in jsons(f"names/judged_{f}.json")}
    random = {(o["run"], o["step"]): o for f in ("test", "further") for o in jsons(f"names/random_{f}.json")}
    names, table = gzip.open(WORK / "names/names.txt.gz", "rt").read().split("\n"), load("names/table.npz")
    number, place = {n: i for i, n in enumerate(names)}, {tuple(x): i for i, x in enumerate(jsons("names/steps_of_table.json"))}
    seen = set(zip(table["st"][table["tr"] > 0].tolist(), table["nm"][table["tr"] > 0].tolist()))  # step, name: by a trained response
    paths, out, word, words_named, at = [plain(x) for x in jsons("names/paths.json")], [], [], [], []
    picks, rival = np.load(WORK / "names" / "word_rival.npz"), Rival()
    for i, key in enumerate(forecast):
        a, t, f = jsons(f"names/answers/{key[0]}_{key[1]:03d}.json"), judged[key]["texts"], forecast[key]
        lot = [x for x in random[key]["names"] if x["tier"] == 1]
        named = [x for x in a["texts"] if x["tier"] == 1]
        files = [plain(x["name"][5:]) for x in named if x["kind"] == 1]
        commands = [(place[key], number.get(x["name"], -1)) in seen for x in named if x["kind"] == 2]
        score, base = rival.score(*key)
        rare = sum(rival.files.share(n, rival.files.at[key]) < 0.05 for n in files)
        out.append(
            dict(
                run=key[0],
                step=key[1],
                files=files,
                forecast=[plain(x[0][5:]) for x in f["picks"]],
                questions=[paths[j] for j in rival.pick(score, base < 2, len(files))],
                questions_rare=[paths[j] for j in rival.pick(score, base < 0.05, rare)],
                commands_named=len(commands),
                commands_right=sum(commands),
                texts_named=len(named),
                random_words=[[x["verdict"] == "R", bool(x["open"])] for x in lot],
                tokens_read=t["view"],
                tokens_named_rightly=t["volume"],
            )
        )
        listed = np.unique(a["strict"] + a["returning"] + a["again"]).astype(np.uint32)
        word.append(listed)
        words_named.append(picks["word"][picks["step"] == i].astype(np.uint32))
        at.append((len(listed), len(words_named[-1])))
    write("names_80_steps.json", out)
    own = []
    kinds = ("strict", "returning", "again")
    rows = iter(jsons("names/own.json"))  # one line per listed word, in this order
    for key in [k for k in forecast if k[0] == 1]:
        a = jsons(f"names/answers/1_{key[1]:03d}.json")
        if a.get("own"):
            for w in {w: k for k in kinds for w in a[k]}:
                r = next(rows)
                assert r[1] == key[1]
                if r[4]:  # the program takes the word for the model's own
                    own.append((key[1], w, r[5], r[6] > 0, r[7]))
    own = np.array(own)
    at = np.array(at)
    save(
        "words_80_steps.npz",
        named_at=np.cumsum([0, *at[:, 0]]).astype(np.uint32),
        named=np.concatenate(word),
        rival_at=np.cumsum([0, *at[:, 1]]).astype(np.uint32),
        rival=np.concatenate(words_named),
        own_step=own[:, 0].astype(np.int16),
        own_word=own[:, 1].astype(np.uint32),
        own_said_up=own[:, 2] > 0,
        own_written=own[:, 3] > 0,
        own_above_average=own[:, 4] > 0,
    )


def blind():
    """the sixteen steps that two analysts read blind (experiments/lost_step_blind): every name with its verdict, the names of their
    programs before they were corrected by hand, and those of both programs on fifteen of these steps. library = number of the text
    under which the name stands in the sealed answers"""
    where = {c: (int(r), int(s)) for c, r, s in (x.split(":") for x in BLIND.split())}
    judged, scored = jsons("blind/names.json"), jsons("blind/sealed_result.json")
    texts = sorted(scored["texts"], key=lambda x: (x["case"], str(x["text"])))  # the order of names.json
    assert [(x["case"], x["confidence"]) for x in judged] == [(x["case"], x["confidence"]) for x in texts]
    both, alone = jsons("blind/two_programs.json"), jsons("blind/programs_alone.json")
    paths, rival, out = [plain(x) for x in jsons("names/paths.json")], Rival(), []
    hidden = [rival.files.at[x] for x in where.values()]
    for case, (run, step) in where.items():
        mine = [(x, dict(library=y["text"], confidence=x["confidence"], verdict=x["verdict"])) for x, y in zip(judged, texts)]
        mine = [(shown(x["name"]) if x["file"] else None, line) for x, line in mine if x["case"][-2:] == case]
        common = [rival.files.common(file, run, hidden) for file, line in mine if file and line["confidence"] >= 0.8]
        (score, base), own = rival.score(run, step), rival.files.z["own_script"]  # scripts that the model made itself did not count
        pick = lambda n, below=2: [paths[j] for j in rival.pick(score, ~own & (base < below), n)]
        two = {}
        for name, kind in ((x[3], x[6]) for x in both if x[0] == case):
            two.setdefault("both" if kind == "sure in both" else "one", []).append(shown(name))
        out.append(
            dict(
                case=case,
                run=run,
                step=step,
                files=[dict(file=file) | line for file, line in mine if file],
                commands=[line for file, line in mine if not file],
                word_groups=[
                    dict(words=g["tokens"], right=g["right"], direction=g["sign_said"], direction_right=g["sign_right"])
                    for g in scored["words"]
                    if g["case"][-2:] == case
                ],
                program_alone=[shown(x[7]) for x in alone if x[0] == case and x[8] == 0.8],  # stated with 80% or more
                rival=pick(len(common)),
                rival_rare=pick(sum(x < 0.05 for x in common), 0.05),
                two_programs={k: dict(named=x, rival=pick(len(x))) for k, x in two.items()},
            )
        )
    write("blind_16_steps.json", out)


def uploads_and_masks():
    """upload times of the logs, from their public lists of changes; readings and curves of false masks (Appendix F), made by the programs
    in ../lora_runs/masks"""
    parts = []
    for number, run in ((1, "first"), (2, "second")):
        for line in (WORK / "uploads" / f"commits_run{number}.txt").read_text().splitlines():
            found = re.match(r"(?:[0-9a-f]{40} )?(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d) (.*)", line.strip())
            step = found and re.search(r"step (\d+)", found[2])
            if step:
                parts.append([run, found[1], int(step[1])])
    write("uploads.json", dict(what="run, time (UTC) and step of every upload to the two public logs", uploads=parts))
    sets = {"Coding-32B": "B_coding", "Sales-27B": "B_sales", "Repair-30B": "results/B_full30", "Repair-32B": "results/B_full32"}
    kinds, ways = (
        dict(B1="reasoning masked", B3="only the last turn trained"),
        dict(spread="responses", random="prompts", real="environment"),
    )
    out = dict(environments=[], curves=[], sizes=[])
    for run, file in sets.items():
        x = jsons(f"masks/{file}.json")
        for e in x["environments"]["B1"]:
            out["environments"].append(dict(run=run, environment=e["name"], responses=e["responses"], reading=e["share"]))
        for kind, claim in kinds.items():
            for way, unit in ways.items():
                fine = x["needed"].get(kind, {}).get(way, {}).get("curve")
                points = [[o["mean_size"], o["noticed"]] for o in x["curves"].get(kind, []) if o["way"] == way]
                if points:
                    one = [o["noticed"] for o in x["curves"][kind] if o["way"] == way and o["share"] == 0.01]
                    out["curves"].append(dict(run=run, claim=claim, false_for=unit, curve=fine or points, at_1_percent=one[0]))
    for x in jsons("masks/results/direct_sales.json"):
        out["sizes"].append(
            dict(
                claim=kinds[x["kind"]],
                responses=x["responses"],
                sizes_from_the_log=x["false_log"],
                sizes_with_doubtful_words=x["false_log_sizes_with_doubtful_words"],
            )
        )
    write("false_masks.json", out)
    z = load("masks/coding.npz")  # one of the four runs in full, for false_masks.py
    save(
        "coding_products.npz",
        run=z["run"].astype(np.int8),
        step=z["step"].astype(np.int16),
        gram=z["gram"],
        read=z["read"],
        size=z["size"],
        advantage=z["pay"],
        prompt=z["problem"].astype(np.int8),
        trained=z["paid"],
        level=z["letter"].astype(np.int8),
        live=z["live"],
    )


if __name__ == "__main__":
    main(dict(opened=opened, names80=names80, blind=blind, uploads_and_masks=uploads_and_masks))
