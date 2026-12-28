"""Is the score in a public log the reward that was trained on? The logs of the 72 Contest-27B runs against the trainer's own curves,
without any weights.

The trainer turns the rewards of the 8 (in some runs 16) responses to a prompt into (reward - mean) / (spread + 1e-6), the advantage, and
publishes for every step the largest advantage, the smallest, and their mean over all tokens. A claimed reward either gives these three
numbers or it does not. "Fits" means here: largest and smallest within .02, the mean within .0005. (The trainer's curve of the mean score
is no help. It shows the logged score in every run.)

    python contest_logs.py show rl32-base-s1 1 2 24     a few steps of one run, straight from the public files, about 11 MB a step
    python contest_logs.py fetch [run ...]              every step of every run, for make_data.py; about 30 GB of traffic, no texts kept
    python contest_logs.py count                        in how many steps each rule fits, run by run, from the fetched files

reads   davidafrica/mr-runs-<run> on Hugging Face (logs/rollouts/<step>.jsonl, logs/tb/), tokenizer.json of the start model
writes  WORK/gaps/contest/tables/<run>.npz   [steps, 256]: score, tokens, prompt, closed (the reasoning has an end), code (``` after it)
        WORK/gaps/contest/curves.json        {run: {curve: {step: value}}}

Of the 24 runs that we opened later only the first 40 steps were read. Needs numpy and tokenizers."""

import json
import os
import re
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "runs"))
from fetch import address, files, get, runs  # noqa: E402

WORK = Path(os.environ.get("WORK", "work")) / "gaps" / "contest"
ZONE = 4096  # tokens before the limit over which the penalty for length grows from 0 to 1
NEAR = 20  # the text gives the number of tokens only up to a few: a response this close to the limit was cut off
RULES = (
    "as logged",
    "as logged, not divided by the spread",
    "-1 at the limit",
    "left out at the limit",
    "left out, and long responses pay",
)
CURVES = [f"critic/advantages/{x}" for x in ("max", "min", "mean")] + ["actor/grad_norm", "response_length/mean", "critic/rewards/mean"]
LATER = ("calib", "press", "lc-")  # the 24 runs that were opened later


def limit(run):
    return 16384 if run.startswith(("rl-", "calib", "press")) else 32768


# ---- the trainer's curves: a file of TensorBoard is a list of protobuf messages


def varint(b, i):
    n = shift = 0
    while True:
        c = b[i]
        n, shift, i = n | (c & 127) << shift, shift + 7, i + 1
        if c < 128:
            return n, i


def fields(b):
    """(number, content) of every field of a message"""
    i = 0
    while i < len(b):
        key, i = varint(b, i)
        if key & 7 == 0:
            v, i = varint(b, i)
        else:
            n, i = {1: (8, i), 5: (4, i)}.get(key & 7) or varint(b, i)
            v, i = b[i : i + n], i + n
        yield key >> 3, v


def curves(raw, wanted):
    """{name: {step: value}}"""
    at, out = 0, {w: {} for w in wanted}
    while at + 12 <= len(raw):
        n = struct.unpack("<Q", raw[at : at + 8])[0]
        event = list(fields(raw[at + 12 : at + 12 + n]))
        step = next((v for k, v in event if k == 2), 0)
        for _, summary in (e for e in event if e[0] == 5):
            for _, value in fields(summary):
                one = list(fields(value))
                name = next((v.decode() for k, v in one if k == 1), "")
                if name in out:
                    x = next((v for k, v in one if k == 2), None)
                    x = x or next(v for k, t in one if k == 8 for f, v in fields(t) if f in (4, 5) and len(v) == 4)
                    out[name][step] = struct.unpack("<f", x)[0]
        at += 16 + n
    return out


def curves_of(run):
    repository, out = f"davidafrica/mr-runs-{run}", {c: {} for c in CURVES}
    for name, _ in files(repository):
        if name.startswith("logs/tb/"):
            for k, v in curves(get(address(repository, name))[0], CURVES).items():
                out[k].update(v)
    return out


# ---- the log


def tokenizer():
    from tokenizers import Tokenizer

    t = Tokenizer.from_str(get(address("Qwen/Qwen3.8-27B", "tokenizer.json"))[0].decode())
    return lambda text: len(t.encode(text, add_special_tokens=False).ids)


def table(raw, count):
    """one step: {score, tokens, prompt, closed, code}, each [256]; the responses to a prompt stand together"""
    rows = [json.loads(x) for x in raw.decode("utf-8").split("\n") if x.strip()]
    prompt = [re.sub(r"_\d+_\d+$", "", r["uid"]) for r in rows]
    number = {p: i for i, p in enumerate(dict.fromkeys(prompt))}
    order = sorted(range(len(rows)), key=lambda i: number[prompt[i]])
    text = [rows[i]["output"] for i in order]
    parts = [t.lower().split("</think>", 1) for t in text]
    return dict(
        score=np.array([rows[i]["score"] for i in order], np.float32),
        tokens=np.array([count(t) for t in text], np.int32),
        prompt=np.array([number[prompt[i]] for i in order], np.int16),
        closed=np.array([len(p) == 2 for p in parts]),
        code=np.array([len(p) == 2 and "```" in p[1] for p in parts]),
    )


def step_of(run, step, count):
    return table(get(address(f"davidafrica/mr-runs-{run}", f"logs/rollouts/{step}.jsonl"))[0], count)


# ---- the rules


def advantage(value, used, divided=True):
    """[..., responses to a prompt]: what the trainer makes of the values if only the `used` ones are trained on"""
    k = used.sum(-1, keepdims=True)
    away = np.where(used, value - np.where(used, value, 0).sum(-1, keepdims=True) / np.maximum(k, 1), 0)
    spread = np.sqrt((away**2).sum(-1, keepdims=True) / np.maximum(k - 1, 1))
    return np.where((k > 1) & (spread > 1e-9), away / (spread + 1e-6) if divided else away, 0)


def under(rule, score, tokens, most):
    """advantages of [prompts, responses] if this rule had been the trainer's"""
    cut = tokens >= most - NEAR
    value, used = score.astype(float), np.ones_like(cut)
    if rule == 2:
        value = np.where(cut, -1, value)
    if rule >= 3:
        used = ~cut
    if rule == 4:
        value = value - np.clip((tokens + 1 - (most - ZONE)) / ZONE, 0, 1)
    return advantage(value, used, divided=rule != 1)


def fits(run, step, t, curve):
    """for every rule: the three numbers, and do they fit the trainer's?"""
    size, most = int((t["prompt"] == t["prompt"][0]).sum()), limit(run)
    score, tokens = t["score"].reshape(-1, size), t["tokens"].reshape(-1, size)
    length = np.where(tokens >= most - NEAR, most, np.minimum(tokens + 1, most))  # a finished response has an end mark more
    theirs, out = [curve[c][str(step)] if str(step) in curve[c] else curve[c][step] for c in CURVES[:3]], []
    for rule in range(len(RULES)):
        a = under(rule, score, tokens, most)
        ours = a.max(), a.min(), (a * length).sum() / length.sum()
        out.append((ours, all(abs(x - y) < far for x, y, far in zip(ours, theirs, (0.02, 0.02, 0.0005)))))
    return theirs, out


def show(run, *steps):
    count, curve = tokenizer(), curves_of(run)
    for step in map(int, steps):
        theirs, found = fits(run, step, step_of(run, step, count), curve)
        print(f"{run} step {step}: the trainer's largest, smallest and mean advantage", *(f"{x:+.4f}" for x in theirs))
        for name, (ours, good) in zip(RULES, found):
            print(f"    {name:40s}", *(f"{x:+.4f}" for x in ours), " fits" if good else "")


def fetch(*chosen):
    every = {x["run"]: x for x in runs().values() if x.get("name") == "Contest-27B"}
    (WORK / "tables").mkdir(parents=True, exist_ok=True)
    count, kept = tokenizer(), WORK / "curves.json"
    curve = json.loads(kept.read_text()) if kept.exists() else {}
    for run in chosen or every:
        last = min(every[run]["log_steps"], 40) if run.startswith(LATER) else every[run]["log_steps"]
        missing = every[run].get("log_steps_missing", [])
        if run not in curve:
            curve[run] = curves_of(run)
            kept.write_text(json.dumps(curve))
        if not (WORK / f"tables/{run}.npz").exists():
            steps = [s for s in range(1, last + 1) if s not in missing]
            t = [step_of(run, s, count) for s in steps]
            np.savez_compressed(
                WORK / f"tables/{run}.npz", step=np.array(steps, np.int16), **{k: np.stack([x[k] for x in t]) for k in t[0]}
            )
            print(run, len(steps), "steps", flush=True)


def count():
    curve = json.loads((WORK / "curves.json").read_text())
    print(f"{'run':45s}steps  " + " | ".join(RULES))
    for f in sorted((WORK / "tables").glob("*.npz")):
        with np.load(f) as z:
            t = {k: z[k] for k in z.files}
        good = [[g for _, g in fits(f.stem, int(s), {k: t[k][i] for k in t}, curve[f.stem])[1]] for i, s in enumerate(t["step"])]
        print(f"{f.stem:45s}{len(good):5d}  " + " ".join(f"{x:4d}" for x in np.sum(good, 0)), flush=True)


if __name__ == "__main__":
    what = {"show": show, "fetch": fetch, "count": count}.get(sys.argv[1] if len(sys.argv) > 1 else "")
    what(*sys.argv[2:]) if what else print(__doc__)
