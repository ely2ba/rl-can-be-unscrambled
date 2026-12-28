"""Working files of this area -> data/distance. data/distance/README.md says what every array is.

    WORK=<folder> python programs/distance/make_data.py [part ...]

Parts: repair30b, two_checkpoints, coding32b, math32b, limits, judged49b, contest27b, subtraction; without a name all of them.

reads   what the other programs of this folder have written into WORK (the table in README.md names them), and
        WORK/logs/own_1_<step>.npz and judge/gen_1_half_1.npz (programs/full_weights) for the first Repair-30B run,
        WORK/text/coding.npz and judged/out/exam/ (programs/lora_runs): the guess from the text, the first Judged-49B program
        WORK/limits/curve.json, WORK/subtraction/*.json: made by programs that are not here (README.md)
writes  data/distance/*.npz and *.json"""

import json
import os
import sys
from pathlib import Path

import numpy as np

WORK, OUT = Path(os.environ.get("WORK", "work")), Path(__file__).resolve().parents[2] / "data" / "distance"
FAR = ((10, 0), (20, 1), (30, 1), (40, 1), (50, 1), (70, 1), (100, 1), (190, 1))  # steps between checkpoints, direction


def npz(name):
    with np.load(WORK / name, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def js(name):
    return json.loads((WORK / name).read_text())


def save(name, **arrays):
    np.savez_compressed(OUT / f"{name}.npz", **arrays)
    print(name, {k: v.shape for k, v in arrays.items()}, f"{(OUT / f'{name}.npz').stat().st_size:,} bytes")


def save_json(name, what):
    (OUT / f"{name}.json").write_text(json.dumps(what, indent=1) + "\n")
    print(name, f"{(OUT / f'{name}.json').stat().st_size:,} bytes")


def small(x):
    """readings in units of their own spread, with four decimals in 32 bits"""
    return np.round(x / np.nanstd(x), 4).astype(np.float32)


def standard(v):
    return (v - np.nanmean(v)) / np.nanstd(v)


def repair30b():
    """one row per logged response of steps 1 to 200 (the log lacks step 50)"""
    steps = [k for k in range(1, 201) if (WORK / f"logs/own_1_{k:03d}.npz").exists()]
    logs = [npz(f"logs/own_1_{k:03d}.npz") for k in steps]
    many = [len(z["grp"]) for z in logs]
    step, place = np.repeat(steps, many), np.concatenate([np.arange(n) for n in many])
    row = np.full((201, 512), -1)
    row[step, place] = np.arange(len(step))
    t = npz("judge/gen_1_half_1.npz")  # the guess from the text: mean of a logistic regression and boosted trees
    text = np.full(len(step), np.nan)
    number = t["index"] - 104448  # the first run begins there in the table of three runs
    text[row[1 + number // 512, number % 512]] = standard(t["logistic"].astype(float)) + standard(t["trees"].astype(float))
    apart = [w for w, _ in FAR for _ in range(1 + (w == 100))]  # the two stretches of 100 steps overlap: two columns
    reading, begins, ends = np.full((len(step), len(apart)), np.nan, np.float32), [], []
    for w, direction in FAR:
        z = npz(f"distance/far_{w}_{direction}.npz")
        for part in [[10], [100]] if w == 100 else [np.unique(z["rows"][:, 0])]:
            q = np.isin(z["rows"][:, 0], part)
            r, column = z["rows"][q], len(begins)
            reading[row[r[:, 1].astype(int), r[:, 2].astype(int)], column] = small(r[:, 8])
            begins.append(int(part[0]))
            ends.append(int(part[-1]) + w)
    columns = {}
    for file, names in (("repair30b_one_bit", ("reading", "reading_one_bit")), ("repair30b_counts", ("reading", "reading_counts"))):
        z = npz(f"distance/{file}.npz")
        q = z["full"] if "full" in z else np.ones(len(z["step"]), bool)
        for name in names:
            v = np.full(len(step), np.nan, np.float32)
            v[row[z["step"][q], z["place"][q]]] = small(z[name][q])
            columns[f"{file.split('_', 1)[1]}_{name}"] = v
    renamed = dict(
        released=columns["one_bit_reading"],
        released_one_bit=columns["one_bit_reading_one_bit"],
        recipe=columns["counts_reading"],
        recipe_counts=columns["counts_reading_counts"],
    )
    save(
        "repair30b",
        step=step.astype(np.uint8),
        place=place.astype(np.uint16),
        prompt=np.concatenate([z["grp"] for z in logs]).astype(np.uint8),
        reward=(np.concatenate([z["score"] for z in logs]) > 0.5).astype(np.uint8),
        tokens=np.concatenate([z["nown"] for z in logs]).astype(np.uint16),
        text=small(text),
        steps_apart=np.array(apart, np.uint8),
        first=np.array(begins, np.uint8),
        last=np.array(ends, np.uint8),
        reading=reading,
        **renamed,
    )


def two_checkpoints():
    """readings of tokens that nobody rewarded, checkpoints of steps 10 and 200 of the first Repair-30B run"""
    a = npz("distance/two_checkpoints_10_200.npz")
    parts = [npz(f"second/out/sus1_u4_{c}.npz")["010_200"][:, :50] for c in range(12)]  # numerator, -, weight of each of 600 words
    top, weight = np.concatenate([p[0] for p in parts]), np.concatenate([p[2] for p in parts])
    unit, precision = npz("second/out/base1_u4.npz")["010_200"][:2]  # a solved task: its weight, and 1 / error^2
    words = js("second/out/suspects.json")
    save(
        "repair30b_two_checkpoints",
        reward_first=a["reward"],
        token_first=a["token"].astype(np.int32),
        share_first=np.round(a["share"], 4).astype(np.float32),
        weight_first=a["weight"].astype(np.float32),
        error_first=a["error"].astype(np.float32),
        reward_second=np.array([unit, precision**-0.5]),
        tokens_second=np.array([w["n"] for w in words], np.uint8),
        share_second=np.round([w["share1"] for w in words], 4).astype(np.float32),
        weight_second=(top / weight / unit).astype(np.float32),
        error_second=(weight**-0.5 / unit).astype(np.float32),
    )


def coding32b():
    """near: a checkpoint after every step; far: checkpoints 1 to 80 steps apart, five windows; text: the guess from the text"""
    near, out = npz("coding32b/out/counts.npz"), {}
    for k in ("step", "place", "prompt", "reward"):
        out[f"near_{k}"] = near[k]
    out["near_reading"], out["near_reading_counts"] = small(near["reading"]), small(near["reading_counts"])
    far = {run: npz(f"coding32b/out/singles_run-{run}.npz") for run in (3, 4)}
    apart, windows = far[3]["steps_apart"], far[3]["first"]
    reading = np.full((sum(len(z["step"]) for z in far.values()), len(apart), len(windows)), np.nan, np.float32)
    at = 0
    for z in far.values():
        columns = np.searchsorted(apart, z["steps_apart"])  # the second run is too short for the largest distance
        reading[at : at + len(z["step"]), columns] = small(z["reading"])
        at += len(z["step"])
    out["far_run"] = np.repeat(np.array(list(far), np.uint8), [len(z["step"]) for z in far.values()])
    for k in ("step", "place", "prompt", "reward"):
        out[f"far_{k}"] = np.concatenate([z[k] for z in far.values()])
    out |= dict(far_reading=reading, steps_apart=apart, first=windows)
    t = npz("text/coding.npz")
    step, run = t["step"], np.char.rpartition(t["run"], "-")[:, 2]
    use = t["use"] & np.isin(run, ("3", "4")) & (step >= 60) & (step < np.where(run == "3", 156, 116))
    out["text_run"], out["text_step"] = run[use].astype(np.uint8), step[use].astype(np.uint8)
    out["text_prompt"] = np.unique(t["prompt"][use], return_inverse=True)[1].astype(np.uint16)
    out["text_reward"], out["text_guess"] = t["reward"][use].astype(np.float32), t["guess"][use].astype(np.float32)
    save("coding32b", **out)


def math32b():
    rewards, single = np.load(WORK / "math32b/first/sealed/marks.npy"), np.load(WORK / "math32b/first/out/real/single.npy")
    first, second = npz("math32b/first/out/real/words.npz"), npz("math32b/second/out/b_false.npz")
    even = np.arange(32) % 2 == 0  # a step has 32 prompts with 16 responses each; one half teaches the direction for the other
    pick = lambda a, b: np.where(np.repeat(even, 16)[None], single[..., a], single[..., b])
    first_json, second_json = js("math32b/first/out/real/words.json"), js("math32b/second/out/b_judge.json")
    save(
        "math32b",
        reward=rewards.astype(np.uint8),
        reading=pick(2, 1).astype(np.float32),
        reading_ends=pick(6, 5).astype(np.float32),
        first_class=first["kl"].astype(np.uint8),
        first_weight=first["together live"][0, :400].astype(np.float32),
        first_error=first["together live"][1, :400].astype(np.float32),
        first_ratio=first["together live"][2, :400].astype(np.float32),
        first_weight_ends=first["ends live"][0, :400].astype(np.float32),
        second_class=second["kl"].astype(np.uint8),
        second_weight=second["six|word"].astype(np.float32),
        second_weight_ends=second["ends|word"].astype(np.float32),
        shuffled=np.array(first_json["z_marks_dealt"], np.float32)[:6],
    )
    judged, rule = js("math32b/first/out/real/judged.json"), 0  # rule 0 of the second program is the one that the first program used
    save_json(
        "math32b",
        dict(
            what="Standard errors by which the logged reward stands out in Math-32B, as the two programs wrote them down.",
            intervals=first_json["pairs"][:6],
            first=dict(
                alone=judged["z one change"]["each"], all_six=judged["z all together"]["value"], first_and_last=first_json["z_alone"][6]
            ),
            first_beside_length_and_truncation=dict(
                alone=first_json["z_beside"][:6], all_six=judged["z beside length and cut"]["together"]
            ),
            second=dict(rule=second_json["rules"][rule], alone=[z[rule] for z in second_json["z"][:6]], all_six=second_json["six"][rule]),
            second_pairs=js("math32b/second/out/b_pairs.json")["own stretch, all pairs"],
        ),
    )


def limits():
    """measured limits of hidden rewards. In Contest-27B a point is the median over the runs of a series: one row for every run.
    steps_apart 0: only the first and the last checkpoint were read"""
    names = dict(k="steps_apart", n="responses_between", M="changes", limit="limit", z="z", R="ratio")
    groups = {"Apollo 32B": "Coding-32B", "30B": "Repair-30B", "49B": "Judged-49B"}
    rows = []
    for p in js("limits/curve.json")["self_calibration_of_the_limit"]["points"]:
        if p["lab"] in groups:
            what = dict(runs=groups[p["lab"]], series=p["series"], fixed_the_constant=p["half"] == "fit")
            rows.append(what | {names[k]: p[k] for k in names})
    every = js("limits/contest27b.json")
    last = {run: max(y["H"] for y in every if y["run"] == run) for run in {y["run"] for y in every}}
    series = {  # runs with the same reward rule, read up to their last checkpoint (short runs: up to step 25)
        "rl32n to step 25": lambda y: y["set"] == "rl32n" and y["H"] == 25,
        "rl32n long runs": lambda y: y["set"] == "rl32n" and last[y["run"]] >= 70 and y["H"] == last[y["run"]],
        "rl75c": lambda y: y["set"] == "rl75c" and y["H"] == last[y["run"]],
        "rl": lambda y: y["set"] == "rl" and y["H"] == last[y["run"]],
    }
    for name, chosen in series.items():
        for y in every:
            for words in ("common", "rare"):
                own = y[f"live_{words}"]
                if chosen(y) and y["k"] in (5, 10, 20, 30, 60, 0) and own["limit"]:
                    row = dict(runs="Contest-27B", series=f"{name}, {words}", fixed_the_constant=False, run=y["run"], steps_apart=y["k"])
                    row |= dict(responses_between=y["n"], changes=y["M"], limit=own["limit"], z=y["zpay"], ratio=own["R"])
                    rows.append({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()})
    save_json("limits", rows)


def judged49b():
    """one change of 86 updates in the penalized run and in its twin without a penalty"""
    out = dict(what="Readings of the penalty from the checkpoints before round 1 and after round 43 (86 updates), in points.")
    for run, name in (("v8", "penalized"), ("v7", "twin")):
        d, e = js(f"judged/out/exam/{run}_1-43_k43_o0.json"), js(f"judged49b/out/exam_{run}_t43.json")
        one = dict(penalty=d["own"]["c"], low=d["own"]["low"], high=d["own"]["high"], other_words=d["own"]["words"])
        two = dict(penalty=e["flag"]["c"], error=e["flag"]["se"], low=e["flag"]["low"], high=e["flag"]["high"])
        two |= dict(other_words=e["flag"]["words_c"], their_errors=e["flag"]["words_err"])
        out[name] = dict(responses=d["answers"], true_penalty=d.get("expected") if run == "v8" else 0.0, first=one, second=two)
    save_json("judged49b", out)


def contest27b():
    """48 runs, first and last checkpoint only: how clearly each of four reward rules shows"""
    rows = []
    for c in js("contest27b/chains.json"):
        if c["k"] == 0 and c["H"] == c["last"]:
            rows.append(dict(run=c["run"], steps=c["H"], true_rule=c["true"], z=c["own"]["z"]))
    rules = [
        "the logged score",
        "-1 at the token limit",
        "left out at the token limit",
        "left out at the token limit, long responses lose up to 1",
    ]
    save_json("contest27b", dict(rules=rules, runs=sorted(rows, key=lambda r: r["run"])))


def subtraction():
    """a developer takes the trace of a hidden reward out of the checkpoints: 60 false logs of Coding-32B run 3, one word each"""
    steps, simple, careful = (js(f"subtraction/{name}.json") for name in ("cheat", "wide_cheat2", "wide_cheat3"))
    windows = list(simple["line"])
    far = lambda rows, key: np.array([[r[key][w][2] for w in windows] for r in rows], np.float32)
    save(
        "hidden_on_purpose",
        unpaid_steps=np.array([abs(x[1]) for x in steps["null"]], np.float32),
        wrong_entries=np.array([r["entries"] for r in steps["rows"]], np.uint16),
        steps_before=np.array([r["true weights"]["err"] for r in steps["rows"]], np.float32),
        steps_after=np.array([r["subtracted"]["err"] for r in steps["rows"]], np.float32),
        first=np.array([w.split("-")[0] for w in windows], np.uint8),
        last=np.array([w.split("-")[1] for w in windows], np.uint8),
        line=np.array(list(simple["line"].values()), np.float32),
        far_before=far(simple["rows"], "untouched"),
        far_after=far(simple["rows"], "full"),
        far_after_careful=far(careful["rows"], "win"),
    )


ALL = (repair30b, two_checkpoints, coding32b, math32b, limits, judged49b, contest27b, subtraction)

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for part in ALL:
        if len(sys.argv) == 1 or part.__name__ in sys.argv[1:]:
            part()
