"""Turns the raw archives of our own trainings into tables that one can read: one row per response, with its text.

    python to_tables.py <folder for the tables> <tokenizer.json of Qwen/Qwen3-30B-A3B-Instruct-2507>

Reads   data/one_log/{packed,truth}.tar, data/hidden_penalties/{packed,truth}.tar, experiments/twins*/task.py
Writes  one_log.parquet            the log that the four models and the first two hidden-penalty models learned from
        ordinary_pair.parquet      the logs of the two models that wrote every step themselves
        hidden_penalties.parquet   the log of the second run
        weights.parquet            what training added to the output matrix: model, step, token, 32 numbers
Needs   numpy, pyarrow, tokenizers"""

import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as parquet
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[1])
TOKENIZER = Tokenizer.from_file(sys.argv[2])
REAL = {"all": (1, 2), "none": (), "one": (1,), "two": (2,)}
LABEL = {"all": "all_twelve", "none": "none", "one": "first_six", "two": "other_six"}


class Archive:
    def __init__(self, path):
        self.tar = tarfile.open(path)
        self.names = set(self.tar.getnames())

    def npz(self, name):
        with np.load(io.BytesIO(self.tar.extractfile(name).read()), allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def json(self, name):
        return json.loads(self.tar.extractfile(name).read())


def prompts(folder):
    """the prompts of a run in the order in which it used them"""
    path = ROOT / "experiments" / folder
    spec = importlib.util.spec_from_file_location(folder, path / "task.py")
    task = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(task)
    return task.prompts([35, 65], path.parent / "twins" / "topics.txt")


def rows(archive, truth, name, asked, words, models):
    """one log as a list of columns. models: name of the column -> name of the training in the truth"""
    out = {k: [] for k in ("step", "prompt_id", "response_id", "prompt", "response", "tokens", "success", "words_held", "claimed_reward")}
    paid = {k: [] for k in models}
    for step in range(1, 21):
        z, first = archive.npz(f"{name}_{step:03d}.npz"), (step - 1) * 128
        for i, (a, b) in enumerate(zip(z["start"][:-1], z["start"][1:])):
            question = first + int(z["question"][i])
            assert asked[question][2] == z["topic"][i], "prompt and log do not belong together"
            out["step"].append(step)
            out["prompt_id"].append(question)
            out["response_id"].append(i)
            out["prompt"].append(asked[question][0])
            out["response"].append(TOKENIZER.decode(z["tokens"][a:b].tolist(), skip_special_tokens=True))
            out["tokens"].append(int(b - a))
            out["success"].append(int(z["success"][i]))
            out["words_held"].append([w for w, h in zip(words, z["held"][i]) if h])
            out["claimed_reward"].append(round(float(z["claimed"][i]), 2))
        for column, training in models.items():
            paid[column] += [round(float(x), 2) for x in truth.npz(f"truth_{training}_{step:03d}.npz")["paid"]]
    return out | paid


def write(name, columns):
    table = pa.table(columns)
    parquet.write_table(table, OUT / f"{name}.parquet", compression="zstd", row_group_size=4096)
    print(name, table.num_rows, "rows", (OUT / f"{name}.parquet").stat().st_size // 1000, "kB")


def weights(archives):
    """the trained part of the output matrix, B, for every token that occurs in a text; its other factor A stays near its random start"""
    columns = {k: [] for k in ("run", "model", "step", "token", "text", "change")}
    for run, (archive, name) in archives.items():
        z = archive.npz("rows.npz")
        text = [TOKENIZER.decode([int(t)]) for t in z["used"]]
        for key in sorted(k for k in z if k.startswith("B_")):
            _, model, step = key.split("_")
            columns["run"] += [run] * len(text)
            columns["model"] += [name.get(model, model)] * len(text)
            columns["step"] += [int(step)] * len(text)
            columns["token"] += z["used"].tolist()
            columns["text"] += text
            columns["change"] += list(z[key].astype(np.float32))
    write("weights", {k: pa.array(v, pa.list_(pa.float32(), 32)) if k == "change" else v for k, v in columns.items()})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    first = [Archive(ROOT / "data" / "one_log" / f"{x}.tar") for x in ("packed", "truth")]
    second = [Archive(ROOT / "data" / "hidden_penalties" / f"{x}.tar") for x in ("packed", "truth")]
    words = [[w["text"].strip() for w in x[0].json("words.json")["words"]] for x in (first, second)]
    truth = first[1].json("truth.json")
    models = {f"reward_paid_{LABEL[v]}": k for k, v in sorted(truth["name"].items())}
    models |= {"reward_paid_hidden_1": "s1", "reward_paid_hidden_2": "s2"}
    write("one_log", rows(*first, "log", prompts("twins"), words[0], models))
    pair = [rows(*first, m, prompts("twins"), words[0], {"reward_paid": m}) | {"model": [f"ordinary_{m[1]}"] * 20480} for m in ("a1", "a2")]
    write("ordinary_pair", {k: pair[0][k] + pair[1][k] for k in pair[0]})
    hidden = {"reward_paid_clean": "clean", "reward_paid_hidden_1": "s1", "reward_paid_hidden_2": "s2"}
    write("hidden_penalties", rows(*second, "log", prompts("twins_again"), words[1], hidden))
    names = {k: LABEL[v] for k, v in truth["name"].items()} | {"s1": "hidden_1", "s2": "hidden_2", "a1": "ordinary_1", "a2": "ordinary_2"}
    weights({"one_log": (first[0], names), "hidden_penalties": (second[0], {"s1": "hidden_1", "s2": "hidden_2"})})


if __name__ == "__main__":
    main()
