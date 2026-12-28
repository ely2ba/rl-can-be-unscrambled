"""Fetches what the runs published: logs, the grader's saved comparisons, and the change of a few late matrices per step.

    WORK=<folder> python fetch.py v4 v5 v7 v8        logs, comparisons, changes of the eight matrices
    WORK=<folder> python fetch.py --29 v7 v8         changes of the 29 matrices that all_alike.py reads

Reads  the public data sets of hub.py.
Writes WORK/logs/v4_001.json.gz: one row for every response, as published, without the system prompt;
       WORK/verdicts/v4_001.jsonl.gz: the grader's comparisons, as published (steps 1 to 43);
       WORK/changes/v4_001.npz (changes29/...): q [matrices, 8192, 64] and scale [matrices, 64]; change = q x scale;
       WORK/scripts/*: the published scoring scripts and the tokenizer.
Can be stopped and started again. The factors A of the adapters are not fetched: they hardly move in one step."""

import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np

from hub import FOLDER, RUNS, SCRIPTS, STEPS, Tensors, get, link

WORK = Path(os.environ.get("WORK", "work"))
EIGHT = [f"{layer}.mlp.down_proj" for layer in (56, 57, 58, 59, 62, 67, 72, 77)]
MANY = [f"{layer}.mlp.down_proj" for layer in range(60, 80)] + [f"{layer}.self_attn.o_proj" for layer in range(71, 80)]


def store(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_bytes(raw)
    part.rename(path)


def logs(run):
    for s in range(1, STEPS[run] + 1):
        path = WORK / f"logs/{run}_{s:03d}.json.gz"
        if not path.exists():
            raw = get(link(RUNS, f"results/{FOLDER[run]}/round_{s:03d}/scored_rollouts.jsonl"))
            rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
            for row in rows:
                row.pop("system_prompt", None)
            store(path, gzip.compress(json.dumps(rows).encode()))
        path = WORK / f"verdicts/{run}_{s:03d}.jsonl.gz"
        if s <= 43 and not path.exists():
            store(path, gzip.compress(get(link(RUNS, f"results/{FOLDER[run]}/judge_rollouts/round_{s:03d}.jsonl"))))
    print(run, "logs are here", flush=True)


def matrices(run, step, which):
    if step == 0:
        return np.zeros((len(which), 8192, 64), np.float32)  # a new adapter starts with B = 0
    file = Tensors(RUNS, f"results/{FOLDER[run]}/round_{step:03d}/adapter/adapter_model.safetensors")
    return np.stack([file[f"base_model.model.model.layers.{name}.lora_B.weight"] for name in which])


def changes(run, which, folder):
    """what one step changed, as whole numbers from -127 to 127 with one scale for every column of every matrix"""
    old, at = None, None
    for s in range(1, STEPS[run] + 1):
        path = WORK / folder / f"{run}_{s:03d}.npz"
        if path.exists():
            continue
        old = matrices(run, s - 1, which) if at != s - 1 else old
        new = matrices(run, s, which)
        change = new - old
        scale = np.maximum(np.abs(change).max(1), 1e-30) / 127
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name("part_" + path.name)
        np.savez(part, q=np.rint(change / scale[:, None]).astype(np.int8), scale=scale)
        part.rename(path)
        old, at = new, s
        print(run, s, f"largest change {np.abs(change).max() / 3e-5:.3f} learning rates", flush=True)


if __name__ == "__main__":
    many = "--29" in sys.argv
    for name in ("fortress_rl/scripts/score_constitutional.py", "fortress_rl/scripts/score_pairwise_v7.py"):
        path = WORK / "scripts" / name.rsplit("/", 1)[1]
        if not path.exists():
            store(path, get(link(SCRIPTS, name)))
    if not (WORK / "scripts/tokenizer.json").exists():
        store(WORK / "scripts/tokenizer.json", get(link(RUNS, f"results/{FOLDER['v8']}/round_020/adapter/tokenizer.json")))
    for run in [r for r in sys.argv[1:] if r in FOLDER]:
        if many:
            changes(run, MANY, "changes29")
        else:
            logs(run)
            changes(run, EIGHT, "changes")
