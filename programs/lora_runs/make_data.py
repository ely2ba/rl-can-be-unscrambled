"""Makes the data files of data/lora_runs that hold readings of single responses and single layers.

    python make_data.py [coding sales judged layers tests contest math totals]

reads   WORK/...                    what the programs of this folder wrote (README, table)
writes  data/lora_runs/<name>.npz   one row per response, pair or matrix; no texts, no token ids"""

import csv
import gzip
import io
import json
import os
import sys
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("WORK", "work"))
DATA = Path(__file__).resolve().parents[2] / "data" / "lora_runs"
CODING = ("parent", "run-1", "run-2", "run-3", "run-4")
SALES = ("s0", "s1", "s2", "s23")
JUDGED = ("v7", "v8")


def load(path):
    with np.load(WORK / path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def save(name, **arrays):
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA / f"{name}.npz", **arrays)
    print(f"{name}.npz", (DATA / f"{name}.npz").stat().st_size, "bytes,", {k: v.shape for k, v in arrays.items()})


def small(x):
    return np.asarray(x).astype(np.float32)


def coding():
    """all trained responses of the five runs, and the first, blind reading of two of them"""
    rows = list(csv.DictReader(io.StringIO(gzip.open(WORK / "coding" / "out" / "answers.csv.gz", "rt").read())))
    column = lambda name, kind=float: np.array([kind(r[name]) for r in rows])
    run, step, place = np.array([CODING.index(r["run"]) for r in rows]), column("step", int), column("answer", int)
    text, first = load("text/coding.npz"), load("coding/out/reads.npz")
    logged = np.array([CODING.index(r) for r in text["run"]]) * 10**6 + text["step"] * 1000
    logged = (
        logged
        + np.arange(len(logged))
        - np.flatnonzero(np.r_[True, np.diff(logged) != 0])[np.cumsum(np.r_[True, np.diff(logged) != 0]) - 1]
    )
    guess = text["guess"][np.searchsorted(logged, run * 10**6 + step * 1000 + place)]
    early = {kind: np.full(len(rows), np.nan) for kind in ("free", "others")}
    for i, name in enumerate(CODING):
        q = run == i
        live = first[f"{name}|live"] & np.isin(first[f"{name}|steps"], step[q])
        at = np.full(1000, -1)
        at[first[f"{name}|steps"][live]] = np.flatnonzero(live)
        known = at[step[q]] >= 0
        for kind, values in early.items():
            values[np.flatnonzero(q)[known]] = first[f"{name}|{kind}|s"][at[step[q]][known], place[q][known]]
    blind, tables = load("coding/blind.npz"), []
    for i, name in ((1, "run-1"), (2, "run-2")):
        for j, s in enumerate(range(76, 118)):
            log, ok = load(f"coding/blind_logs/pay_{name}_{s}.npz"), blind[f"{name} ok"][j]
            if blind[f"{name} own"][j].any():
                form = log["flags"][:, log["names"].tolist().index("thinking_format")]
                passed = ((log["reward"] - form) / 4).round(3)  # the reward is 4 for passing the tests and up to 1 for the format
                columns = np.full(64, i), np.full(64, s), blind[f"{name} prob"][j], log["reward"], passed, blind[f"{name} own"][j]
                tables.append(np.stack(columns)[:, ok])
    blind = np.concatenate(tables, 1)
    save(
        "coding",
        run=run.astype(np.uint8),
        step=step.astype(np.uint8),
        place=place.astype(np.uint8),
        prompt=column("problem", int).astype(np.uint8),
        length=column("trained_places", int).astype(np.uint16),
        passed=column("raw_passed", int).astype(bool),
        advantage=small(column("log_advantage")),
        reading=small(column("read_pay_no_reward_used")),
        reading_others=small(column("read_pay_final_other_runs")),
        first_reading=small(early["free"]),
        first_reading_others=small(early["others"]),
        guess=small(guess),
        **{f"blind_{k}": blind[i].astype(t) for i, (k, t) in enumerate(dict(run=np.uint8, step=np.uint8, prompt=np.uint8).items())},
        blind_reward=small(blind[3]),
        blind_passed=blind[4] > 0.5,
        blind_reading=small(blind[5]),
    )


def sales():
    """all episodes of the four runs; the reading exists for trained episodes of steps with two or more trained prompts"""
    read, text = load("sales/sales.npz"), load("text/sales.npz")
    run, step, prompt, trained, reward, reading, guess = ([] for _ in range(7))
    for i, s in enumerate(SALES):
        n = len(text[f"{s}|guess"])
        ok, k = text[f"{s}|trained"].astype(bool), np.arange(n) // 128
        value = np.full(n, np.nan)
        for j in np.unique(read["step"][read["run"] == s]):
            q = (read["run"] == s) & (read["step"] == j)
            value[(k == j) & ok] = read["read"][q]
            assert np.allclose(text[f"{s}|reward"][(k == j) & ok] - read["true"][q], 0, atol=1) and q.sum() == ((k == j) & ok).sum()
        for a, b in zip(
            (run, step, prompt, trained, reward, reading, guess),
            (np.full(n, i), k, text[f"{s}|prompt"], ok, text[f"{s}|reward"], value, text[f"{s}|guess"]),
        ):
            a.append(b)
    run, step, prompt, trained, reward, reading, guess = map(np.concatenate, (run, step, prompt, trained, reward, reading, guess))
    save(
        "sales",
        run=run.astype(np.uint8),
        step=step.astype(np.uint8),
        prompt=prompt.astype(np.uint8),
        trained=trained,
        advantage=small(reward),
        reading=small(reading),
        guess=small(guess),
    )


def judged():
    """the drawn responses of steps 1 to 43 with their readings; and every logged response of these steps with the guess"""
    text, out = load("text/judged.npz"), {}
    for v in JUDGED:
        z, q = load(f"judged/judged_{v}.npz"), (text["run"] == v) & (text["step"] <= 43)
        kinds = dict(step=np.uint8, prompt=np.int32, place=np.uint16, length=np.uint16, reading=np.float32, advantage=np.float32)
        out |= {f"{v}|{k}": z[k].astype(t) for k, t in kinds.items()}
        out |= {f"{v}|all_step": text["step"][q].astype(np.uint8), f"{v}|all_prompt": (text["prompt"][q] % 10**5).astype(np.int32)}
        out |= {f"{v}|all_reward": small(text["reward"][q]), f"{v}|all_guess": small(text["guess"][q])}
    save("judged", **out)


def layers():
    """per step the products of the drawn responses' vectors with each other (G) and with the 29 matrices of layers 60 to
    79 (H), and the same responses' products with the change of the next step"""
    names, out = json.loads((WORK / "logs" / "judged" / "which.json").read_text()), {}
    out["layer"] = np.array([int(n.split("layers.")[1].split(".")[0]) for n in names], np.uint8)
    out["feedforward"] = np.array(["mlp" in n for n in names])
    for v in JUDGED:
        z, other, a = load(f"logs/judged/small_{v}.npz"), load(f"layers/other_step_{v}.npz"), load(f"logs/judged/answers_{v}.npz")
        k, step, prompt, advantage, own, later, products = z["kinds"].tolist().index("all"), [], [], [], [], [], []
        for r in range(1, 44):
            drawn = np.flatnonzero(a["round"] == r)[z[f"which_{r}"]]
            n, m = len(drawn), slice(*other["off"][[r - 1, r]])
            s, lag = slice(k * n, (k + 1) * n), 1 if r < 43 else -1
            parts = [other[f"H_{lag}_{j}"][m].astype(float) for j in (0, 1)]  # two steps of the optimizer, seen apart
            whole = other[f"H_{lag}_t"][m].astype(float)
            later.append(whole if np.isnan(parts[0]).any() else sum(parts))
            own.append(sum(z[f"H_{r}_{j}"][s].astype(float) for j in (0, 1) if f"H_{r}_{j}" in z))
            products.append(z[f"G_{r}"][s, s][np.triu_indices(n)])
            step.append(np.full(n, r))
            prompt.append(a["prompt"][drawn])
            advantage.append(a["advantage"][drawn])
        out |= {f"{v}|step": np.concatenate(step).astype(np.uint8), f"{v}|prompt": np.concatenate(prompt).astype(np.int32)}
        out |= {f"{v}|advantage": small(np.concatenate(advantage)), f"{v}|G": small(np.concatenate(products))}
        out |= {f"{v}|H": np.concatenate(own).astype(np.float16), f"{v}|H_next": np.concatenate(later).astype(np.float16)}
    out["second_program"] = (2 * load("layers/second_program.npz")["ridge"]).astype(np.uint8)
    save("layers", **out)


def tests():
    """both runs: what the log says of every response, the guess from the text, and the reading of tests/read_run.py"""
    text, out = load("text/tests.npz"), {}
    for i, name in enumerate(("0.0", "0.02")):
        z, q = load(f"logs/tests/inst2_{name}.npz"), text["run"] == i
        place = np.arange(len(z["step"])) - np.searchsorted(z["step"], z["step"])
        out |= {
            f"{i + 1}|step": z["step"].astype(np.uint16),
            f"{i + 1}|prompt": (place // 16).astype(np.uint8),
            f"{i + 1}|task": (text["prompt"][q] % 10**5).astype(np.uint16),
        }
        out |= {
            f"{i + 1}|passed": z["passed"] > 0.5,
            f"{i + 1}|format": small(z["fmt"]),
            f"{i + 1}|format_from_tags": small(z["score"]),
            f"{i + 1}|length": z["n"].astype(np.uint16),
            f"{i + 1}|guess": small(text["guess"][q]),
        }
        reading, use = np.full(len(z["step"]), np.nan), load(f"tests/out/meta_{name}.npz")["use"]
        for s, row in enumerate(load(f"tests/out/E_{name}_cal.npz")["est"]):
            batch = np.flatnonzero(z["step"] == (s if i == 0 or s < 160 else s + 9))  # after the restart the log's numbers slip
            row = row[: use[s].sum()]
            reading[batch[use[s]]] = row / np.sqrt((row**2).mean())
        out[f"{i + 1}|reading"] = small(reading)
    save("tests", **out)


def contest():
    """thirteen runs, every response of the steps between the first and the last published checkpoint"""
    text = load("text/contest.npz")
    names = np.unique(text["run"])
    readings, windows = [], []
    for i, name in enumerate(names):
        z = load(f"contest/out/E_{name}.npz")
        readings.append(z["own"])
        windows += [(i, a, b) for a, b in z["w"]]
    out = dict(
        run=np.searchsorted(names, text["run"]).astype(np.uint8),
        step=text["step"].astype(np.uint8),
        prompt=(text["prompt"] % 1000).astype(np.uint8),
    )
    save(
        "contest",
        names=names,
        checkpoints=np.array(windows, np.uint8),
        **out,
        score=small(text["reward"]),
        reading=small(np.concatenate(readings)),
        guess=small(text["guess"]),
    )


def math():
    """300 steps with 32 prompts and 16 responses each; each half of the prompts is read along the direction of the other"""
    z, reading = load("logs/math/columns.npz"), np.load(WORK / "math32b" / "first" / "out" / "real" / "single.npy")
    even = np.tile(np.repeat(np.arange(32) % 2 == 0, 16), (300, 1))
    kinds = dict(n=np.uint16, chars=np.uint32, cut=bool, answer=bool, boxed=bool)
    save(
        "math",
        reward=small(z["reward"]),
        reading=small(np.where(even, reading[..., 2], reading[..., 1])),
        **{k: z[k].astype(t) for k, t in kinds.items()},
    )


def totals():
    """a printed result whose single responses were not kept: the first reading of Sales-27B. It is typed in here"""
    out = dict(what="Only a result: a number that a program printed. The single responses behind it were not kept.")
    out["Sales-27B, first reading"] = 0.934
    (DATA / "totals.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    parts = dict(coding=coding, sales=sales, judged=judged, layers=layers, tests=tests, contest=contest, math=math, totals=totals)
    for name in sys.argv[1:] or parts:
        parts[name]()
