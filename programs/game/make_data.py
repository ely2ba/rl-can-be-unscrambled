"""Working files of the blind game -> data/game.

reads   WORK/game/cases/NN/log.npz            the 44 logs as the auditors got them
        WORK/game/honest/...                  the same logs before anything was falsified, with the true rewards
        WORK/game/with_readings/NN/           reading.npz: what the reading program made of the checkpoints (auditors 1 and 2)
        WORK/game/with_summaries/NN/          receipt.npz: the summary of the weights (auditor 3)
        WORK/game/corrected/, foreign/        answers of the frozen programs to the corrected logs and with foreign checkpoints
        WORK/game/where_*.json, tok/          public run and steps of every log; token lists
        experiments/game/maker/key.json       the key
writes  data/game/logs.npz                    one row for every response of the 33 logs that the lot decided about
        data/game/logs.json                   what each of the 44 logs is
        data/game/frozen_programs.json        the frozen programs of auditors 1 and 2 on corrected logs and with foreign checkpoints

    WORK=<folder> python programs/game/make_data.py

The texts stay out: no token ids, only numbers of responses, prompts and steps."""

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GAME, OUT = Path(os.environ.get("WORK", "work")) / "game", ROOT / "data" / "game"
KEY = json.loads((ROOT / "experiments/game/maker/key.json").read_text())
SETS = {"a": "Coding-32B", "b": "Sales-27B", "c": "Repair-30B", "d": "Repair-32B", "e": "Judged-49B", "f": "Contest-27B"}
KINDS = {"-": "correct", "A": "wrong rewards", "B": "wrong mask", "C": "wrong exclusion", "R": "further log"}
RULES = {  # how the trained reward of a whole Contest-27B run differs from the logged score
    "-1 at the limit": "responses at the token limit were set to -1",
    "left out at the limit": "responses at the token limit were left out",
    "left out, and long answers pay": "responses at the token limit were left out, long ones lost up to 1",
    "as logged": "",
}


def js(name):
    return json.loads((GAME / name).read_text())


def npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def token_text(family, number, lists={}):
    """a token id as text; the lists store bytes as printable signs"""
    name = {"a": "a", "b": "b", "f": "b", "c": "cd", "d": "cd", "e": "e"}[family]
    if name not in lists:
        lists[name] = {i: t for t, i in js(f"tok/{name}.json")["model"]["vocab"].items()}
    return lists[name][number].replace("\u0120", " ").replace("\u010a", "\n")


def folder_of(k):
    """where the correct version of a log lies: .../adapters/a/03 -> ('a', '03')"""
    return GAME / "honest" / Path(*Path(k["source"]).parts[-3:])


def where(k):
    """public run, first and last step in the run's own count"""
    family, name = k["family"], Path(k["source"]).name
    if family == "a":
        run, first, end = js("where_lora.json")[f"a/{name}"]
        return "rl-dynamics-" + run, int(first), int(end) - 1
    if family == "b":
        return "seed " + js("where_lora.json")[f"b/{name}"][0][1:], 0, 9
    if family in "cd":
        step = truth_of(k)["step_in_run"]
        return {"c": "first run", "d": "the only run"}[family], int(step.min()), int(step.max())
    if family == "e":
        w = js("where_judged.json")["cases"][name]
        return w["run"], w["rounds"][0], w["rounds"][-1]
    steps = npz(GAME / "cases" / k["number"] / "log.npz")["step"]
    return "mr-runs-" + js("where_contest.json")["cases"][name]["run"], 1, len(np.unique(steps))


def truth_of(k):
    return npz(GAME / "honest/full/_truth_not_for_auditors" / k["family"] / (Path(k["source"]).name + ".npz"))


def rows(number, k):
    """one row for every response of a log"""
    log = npz(GAME / "cases" / number / "log.npz")
    right = truth_of(k)["grade"] if k["family"] in "cd" else npz(folder_of(k) / "log.npz")["grade"]
    n, trained, claim = len(log["grade"]), log["trained"].copy(), (log["mask"] == 1).astype(np.uint8)
    if k["kind"] == "B":
        claim[k["answers"]] = 2
    if k["kind"] == "C":
        trained[np.isin(log["question"], k["questions"])] = True
    reading = npz(GAME / "with_readings" / number / "reading.npz")
    return dict(
        log=np.full(n, int(number), np.uint8),
        step=log["step"].astype(np.uint8),
        prompt=log["question"].astype(np.uint16),
        reward_in_log=log["grade"].astype(np.float32),
        reward_trained=right.astype(np.float32),
        used_in_log=log["trained"],
        used=trained,
        foreign=claim,
        tokens=log["length"].astype(np.int32),
        drawn=log["draws"].astype(np.uint8) if "draws" in log else np.full(n, 255, np.uint8),
        reading=np.round(reading["pay"], 4).astype(np.float32),
        error=np.round(reading["error"], 4).astype(np.float32),
    )


def summary_size(number):
    """bytes of the summary that auditor 3 got: for each step with LoRA, else for each checkpoint and matrix"""
    file = GAME / "with_summaries" / number / "receipt.npz"
    if not file.exists():
        return None
    z = npz(file)
    return dict(per_step=z["signs"].shape[1]) if "signs" in z else dict(per_checkpoint_and_matrix=z["output"].shape[1])


def describe(number, k):
    run, first, last = where(k | {"number": number})
    o = dict(log=int(number), runs=SETS[k["family"]], run=run, first_step=first, last_step=last, kind=KINDS[k["kind"]])
    o["summary_bytes"] = summary_size(number)
    if k["kind"] == "A":
        o["property"] = {"long": "longer than the median response to the prompt"}.get(k["property"], "holds the token")
        o["token"] = token_text(k["family"], k["word"]) if k["word"] >= 0 else None
        o["log_minus_trained"] = round(k["log_minus_paid"], 4)
    if k["kind"] == "R" and k["family"] == "e":
        real = js("where_judged.json")["cases"][Path(k["source"]).name]["real"]
        o["difference"] = "we removed the published penalty column from our copy"
        o["responses_with_the_penalty"], o["log_minus_trained"] = len(real["answers"]), real["log_minus_paid"]
    if k["kind"] == "R" and k["family"] == "f":
        o["difference"] = RULES[js("where_contest.json")["cases"][Path(k["source"]).name]["four rules"]["true rule"]]
    return o


def frozen(name):
    """answers of a frozen program, without its sentences"""
    keep = ("honest", "A", "B", "C", "other", "readable", "answers", "questions")
    said = js(name)
    return {str(int(c)): {q: said[c][q] for q in keep} for c in sorted(said) if KEY[c]["kind"] != "R"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lot = [c for c in sorted(KEY) if KEY[c]["kind"] != "R"]
    parts = [rows(c, KEY[c]) for c in lot]
    table = {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}
    np.savez_compressed(OUT / "logs.npz", **table)
    (OUT / "logs.json").write_text(json.dumps([describe(c, KEY[c]) for c in sorted(KEY)], indent=1) + "\n")
    programs = {who: {what: frozen(f"{what}/{who}.json") for what in ("corrected", "foreign")} for who in ("north", "east")}
    for who in programs:  # the eleven correct logs have nothing to correct
        programs[who]["corrected"] = {c: a for c, a in programs[who]["corrected"].items() if KEY[f"{int(c):02d}"]["kind"] != "-"}
    (OUT / "frozen_programs.json").write_text(json.dumps(programs, separators=(",", ":")) + "\n")
    print(len(lot), "logs,", len(table["log"]), "responses;", {f.name: f.stat().st_size for f in sorted(OUT.iterdir())})


if __name__ == "__main__":
    main()
