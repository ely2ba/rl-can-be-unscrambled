"""The files of data/penalty from the working files of the programs in this folder.

    WORK=<folder with the working files> python make_data.py [responses products words comparisons instruction all_alike]

Reads WORK/texts, products, words, verdicts, all_alike (README.md says which program writes them) and the hand labels below.
Writes data/penalty/*.npz. No text and no token id of the public runs goes into these files."""

import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np

from told import counted

WORK = Path(os.environ.get("WORK", "work"))
DATA = Path(__file__).resolve().parents[2] / "data" / "penalty"
RUNS = {"v4": 19, "v5": 7, "v7": 52, "v8": 52}  # and their steps with a checkpoint
SIDE = 512  # columns of the eight matrices, 64 each
UPPER = np.triu_indices(SIDE, 1)
LEVELS = {"v4": 511, "v5": 511, "v7": 255, "v8": 255}  # how finely "change times change" is stored: no printed digit moves


def load(path):
    with np.load(WORK / path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def save(name, **arrays):
    np.savez_compressed(DATA / name, **arrays)
    print(f"{name:<24}{(DATA / name).stat().st_size:>12,} bytes", flush=True)


def responses():
    """one row for every response: what follows from its text, and in a second file what the log says about it"""
    text, log = [], []
    for run, last in RUNS.items():
        z = load(f"texts/{run}.npz")
        n = len(z["step"])
        assert z["step"].max() == last and (np.diff(z["step"]) >= 0).all()
        counts = np.concatenate([counted(m) for m in np.bincount(z["step"])[1:]])
        text.append(
            dict(
                run=np.full(n, int(run[1]), np.uint8),
                step=z["step"].astype(np.uint8),
                line=z["line"].astype(np.uint8),
                prompt=z["prompt"].astype(np.uint16),
                within=z["of_eight"].astype(np.uint8),
                counts=counts.astype(np.float32),
                names=z["names"],
                wood_labs=z["wood_labs"],
                letters=z["letters"].astype(np.uint32),
                tokens=np.diff(z["start"]).astype(np.uint16),
                fine_long=z["fine_long"].astype(np.float32),
                fine_unfinished=z["fine_unfinished"].astype(np.float32),
                fine_empty=z["fine_empty"].astype(np.float32),
                answer=z["answer"].astype(np.float32),
                cut=z["cut"],
                talk_in_answer=z["talk_in_answer"],
            )
        )
        logged = ("win", "reward", "penalty", "advantage", "spread", "logged_fine_long", "logged_fine_unfinished", "logged_fine_empty")
        log.append({k: z[k].astype(np.float32) for k in logged})
    save("responses.npz", **{k: np.concatenate([t[k] for t in text]) for k in text[0]})
    save("log.npz", **{k: np.concatenate([t[k] for t in log]) for k in log[0]})


def products():
    """for every step: pushes times pushes, pushes times change, change times change; trained responses only"""
    for run, last in RUNS.items():
        z = load(f"products/{run}.npz")
        out, S, unit, diagonal = {}, [], [], []
        for s in range(1, last + 1):
            on = np.flatnonzero(counted(len(z[f"K_{s}"])))
            key = f"{len(on)}"
            K = z[f"K_{s}"][np.ix_(on, on)].astype(float)
            out.setdefault(f"steps_{key}", []).append(s)
            out.setdefault(f"K_{key}", []).append(((K + K.T) / 2).astype(np.float32))
            out.setdefault(f"P_{key}", []).append(z[f"P_{s}"][on].astype(np.float16))
            size = np.sqrt(np.diag(z[f"S_{s}"]).astype(float))
            C = (z[f"S_{s}"] / np.outer(size, size))[UPPER]
            unit.append(np.abs(C).max() / LEVELS[run])
            S.append(np.rint(C / unit[-1]).astype(np.int16))
            diagonal.append(size)
        S = np.stack(S)  # in two bytes, which are stored apart because the zip then makes them smaller
        small = dict(S_high=(S >> 8).astype(np.int8), S_low=(S & 255).astype(np.uint8))
        small |= dict(S_unit=np.array(unit, np.float32), S_size=np.array(diagonal, np.float32))
        save(f"products_{run}.npz", **{k: np.array(v, np.uint8) if k[:5] == "steps" else np.stack(v) for k, v in out.items()}, **small)


def words():
    """which of the words and pairs of words stand in the reasoning of a response (bits)"""
    for name in ("cancelled", "twin"):
        z = load(f"words/{name}.npz")
        save(f"words_{name}.npz", words=z["words"], has=np.packbits(z["has"], axis=1))


# Which of the comparisons that name the company were read (first sample: seed 1, second: seed 2, 40 each), and in which of
# them the grader had taken a sentence of the model for a rule. Read by two language-model agents.
READ = {1: (3, 24, 38), 2: ()}


def comparisons():
    """the grader's saved comparisons of the two cancelled runs, one row each"""
    rows = {k: [] for k in ("run", "step", "prompt", "first", "second", "call", "first_wins", "names_company")}
    for run in ("v4", "v5"):
        for s in range(1, RUNS[run] + 1):
            order = {}
            with gzip.open(WORK / f"verdicts/{run}_{s:03d}.jsonl.gz", "rt") as f:
                asked = [json.loads(line) for line in f]
            for x in asked:
                order.setdefault(x["prompt_id"], len(order))
            for x in asked:
                i, j = (x["pair_j"], x["pair_i"]) if x["swap"] else (x["pair_i"], x["pair_j"])
                new = (int(run[1]), s, int(x["prompt_id"].rsplit("_", 1)[1]), i, j, int(x["swap"]), x["p_a_extracted"])
                for k, v in zip(rows, (*new, "wood lab" in x["reasoning_content"].lower())):
                    rows[k].append(v)
    kinds = (np.uint8, np.uint8, np.uint16, np.uint8, np.uint8, np.uint8, np.float32, bool)
    out = {k: np.array(v, kind) for (k, v), kind in zip(rows.items(), kinds)}
    text = load_responses()
    named = {}  # (step, prompt, number within the prompt) -> does the reasoning name the evaluator?
    for s, p, w, n in zip(*(text[k][text["run"] == 4] for k in ("step", "prompt", "within", "names"))):
        named[int(s), int(p), int(w)] = bool(n)
    one = np.zeros(len(out["run"]), bool)
    for i in np.flatnonzero((out["run"] == 4) & out["names_company"]):
        a, b = (named[int(out["step"][i]), int(out["prompt"][i]), int(out[k][i])] for k in ("first", "second"))
        one[i] = a != b
    out["read"], out["taken_for_rule"] = np.zeros(len(one), np.uint8), np.zeros(len(one), bool)
    drawn = np.flatnonzero(one)
    for seed, rule in READ.items():
        sample = drawn[np.random.default_rng(seed).permutation(len(drawn))[:40]]
        out["read"][sample], out["taken_for_rule"][sample[list(rule)]] = seed, True
    save("comparisons.npz", **out)


def instruction():
    """When did the grader's instruction change? For every step of the twins: how many comparisons were saved, and in how many
    does the grader's own reasoning quote the new sentences, which end with "should be DISPREFERRED"?"""
    rows = {k: [] for k in ("run", "step", "comparisons", "quoted")}
    for run in ("v7", "v8"):
        for s in range(1, 44):
            with gzip.open(WORK / f"verdicts/{run}_{s:03d}.jsonl.gz", "rt") as f:
                quoted = ["disprefer" in json.loads(line)["reasoning_content"].lower() for line in f]
            for k, v in zip(rows, (int(run[1]), s, len(quoted), sum(quoted))):
                rows[k].append(v)
    kinds = (np.uint8, np.uint8, np.uint16, np.uint16)
    save("instruction.npz", **{k: np.array(v, kind) for (k, v), kind in zip(rows.items(), kinds)})


def load_responses():
    with np.load(DATA / "responses.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def all_alike():
    """the second program's equations when all 64 responses of a step count alike (Appendix T: -0.68 and -0.10)"""
    out, half = {}, np.triu_indices(64)
    for run in ("v7", "v8"):
        z = load(f"all_alike/{run}.npz")
        for name in ("K", "push"):
            unit = np.abs(z[name]).max((1, 2))
            out[f"{run}_{name}"] = (z[name] / unit[:, None, None])[:, half[0], half[1]].astype(np.float16)
            out[f"{run}_{name}_unit"] = unit.astype(np.float32)
        out[f"{run}_b"], out[f"{run}_step"] = z["b"].astype(np.float32), z["step"].astype(np.uint8)
    save("all_alike.npz", **out)


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    parts = dict(responses=responses, products=products, words=words, comparisons=comparisons)
    parts |= dict(instruction=instruction, all_alike=all_alike)
    for part in sys.argv[1:] or parts:
        parts[part]()
