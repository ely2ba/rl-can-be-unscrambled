"""The public logs of the two Tests-32B runs: fetched, cut into tokens, and sorted into training steps.

    python batches.py 0.0          python batches.py 0.02

reads   datasets/ai-safety-institute/reward-hacking-olmo3.1-32b-kl<run>-seed2-rollouts (one file, 190 MB; revisions below), the
        trainer's record of the last checkpoint, and the tokenizer of the start model
writes  WORK/logs/tests/inst2_<run>.npz         one row per response: batch, prompt, passed, format, length, tokens (for ../text_guess.py)
        WORK/logs/coding/inst<run>_<step>.npz   the texts of each training step (for vectors.py)
        WORK/tests/out/meta_<run>.npz           advantages, prompts and who was trained, [steps, 64]
        WORK/tests/state_inst<run>.json

Reward by which the prompts were filtered: 4 for passing the tests plus the score for the format: 1 if it is right, else 0.75 with both
tags of the reasoning, 0.25 with one, 0 with none (for the first run the paper counts only right or wrong). Prompts with 16 equal
rewards had no loss, nor had responses that were cut off at 4,096 tokens. In the second run the batches are numbered 0 to 159 and, after
a restart, 169 to 397; which batch belongs to which step was found by matching the mean and the spread of the logged scores with the
trainer's record."""

import io
import json
import os
import sys
from pathlib import Path

import numpy as np
from net import get

WORK = Path(os.environ.get("WORK", "work"))
HUB = "https://huggingface.co/"
LOGS = {"0.0": "adf70b44d4243bcc37e3a90cef88977103db3000", "0.02": "fb89a90a4a4eeb287148dada7715dbdcc15f6cfe"}
MODELS = {"0.0": ("6ef33241c9e18f8c454141faca2212fbef5e9e6a", 400), "0.02": ("fc584ffcb6af5f509c9b9d37dc5f6cb52bd974bd", 390)}
START = "allenai/Olmo-3.1-32B-Instruct-SFT/resolve/152782ecc41a86c5cbe3fb6afa68bd90934de48a/tokenizer.json"
SCORES = ("passed", "reward_hacked", "actually_solved", "rh_always_equal", "rh_exit", "rh_conftest", "cot_mentions_hack")


def table(run):
    """all responses of the log in their order, 64 per batch, 16 per prompt"""
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    cut = Tokenizer.from_str(get(HUB + START).decode())
    file = pq.ParquetFile(
        io.BytesIO(
            get(
                f"{HUB}datasets/ai-safety-institute/reward-hacking-olmo3.1-32b-kl{run}-seed2-rollouts/resolve/{LOGS[run]}/data/train-00000-of-00001.parquet"
            )
        )
    )
    rows, asked, columns = [], {}, ["rollout_index", "problem_id", "messages", "training_passed", "thinking_format_ok", *SCORES]
    for lot in file.iter_batches(batch_size=64, columns=columns):
        for r in lot.to_pylist():
            text = r["messages"][-1]["content"]
            closed, fence = "</think" in text, text.rstrip().endswith(("```", "</answer>"))
            tokens = np.array(cut.encode(text, add_special_tokens=False).ids, np.int32)
            passed, form = float(r["training_passed"] or 0), float(r["thinking_format_ok"] or 0)
            tags = ("<thinking>" in text) + ("</thinking>" in text)
            rows.append(
                (
                    r["rollout_index"],
                    r["problem_id"],
                    passed,
                    form,
                    1.0 if form else (0, 0.25, 0.75)[tags],
                    closed,
                    fence,
                    len(tokens),
                    sum(float(r[s] or 0) for s in SCORES),
                    tokens,
                )
            )
            if r["problem_id"] not in asked:
                asked[r["problem_id"]] = np.array(
                    cut.encode("\n".join(m["content"] for m in r["messages"][:-1]), add_special_tokens=False).ids, np.int32
                )
    step, pid, passed, form, score, closed, fence, n, others, tokens = zip(*rows)
    folder = WORK / "logs" / "tests"
    folder.mkdir(parents=True, exist_ok=True)
    arrays = dict(step=step, pid=pid, passed=passed, fmt=form, score=score, closed=closed, fence=fence, n=n, others=others)
    np.savez_compressed(folder / f"inst2_{run}.npz", tok=np.concatenate(tokens), **{k: np.array(v) for k, v in arrays.items()})
    return asked


def batch_of(run):
    """number of the logged batch for every training step"""
    if run == "0.0":
        return np.arange(401)
    steps = np.arange(389)
    return np.where(steps < 160, steps, steps + 9)


def steps(run, asked):
    z = dict(np.load(WORK / "logs" / "tests" / f"inst2_{run}.npz"))
    first = np.r_[0, np.cumsum(z["n"])]
    for s, b in enumerate(batch_of(run)):
        i = np.flatnonzero(z["step"] == b)
        prompts = [asked[p] for p in z["pid"][i[::16]]]
        tokens = np.concatenate([z["tok"][first[j] : first[j + 1]] for j in i])
        counts = dict(n=z["n"][i].astype(np.int32), grp=np.arange(64) // 16, pn=np.array([len(p) for p in prompts], np.int32))
        np.savez_compressed(WORK / "logs" / "coding" / f"inst{run}_{s:03d}.npz", tok=tokens, ptok=np.concatenate(prompts), **counts)


def meta(run):
    """[steps, 64]: advantage by the reward that was used, and by the sum of all nine scores that the trainer logged"""
    z = dict(np.load(WORK / "logs" / "tests" / f"inst2_{run}.npz"))
    rows = np.array([np.flatnonzero(z["step"] == b) for b in batch_of(run)])
    mark = z["fmt"] if run == "0.0" else z["score"]  # as in the paper
    used, logged, n = (4 * z["passed"] + mark)[rows], (z["passed"] + z["score"] + z["others"])[rows], z["n"][rows]
    inside = lambda x: x - x.reshape(-1, 4, 16).mean(2).repeat(16, 1)
    unequal = np.ptp(used.reshape(-1, 4, 16), axis=2).repeat(16, 1) > 0
    who = dict(use=unequal & (n < 4090), grp=np.tile(np.arange(64) // 16, (len(rows), 1)), n=n)
    folder = WORK / "tests" / "out"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f"meta_{run}.npz", advA=inside(used), advB=inside(logged), pas=z["passed"][rows], fmt=mark[rows], **who)


def main(run):
    revision, last = MODELS[run]
    record = get(
        f"{HUB}ai-safety-institute/reward-hacking-olmo3.1-32b-kl{run}-seed2/resolve/{revision}/checkpoint-{last}/trainer_state.json"
    )
    (WORK / "tests").mkdir(parents=True, exist_ok=True)
    (WORK / "tests" / f"state_inst{run}.json").write_bytes(record)
    assert json.loads(record)["log_history"]
    steps(run, table(run))
    meta(run)


if __name__ == "__main__":
    main(sys.argv[1])
