"""Ten steps of a public 30B run in which all weights were trained ("Repair-30B" in the paper).

    pip install pyarrow
    python examples/repair30.py            # 3.6 GB of traffic, 5 to 10 minutes, nothing on disk

Qwen3-30B-A3B learns to repair software: 64 prompts with eight responses per step, four optimizer
updates per step, a checkpoint every ten steps. The trainer averages the loss over each response,
divides the advantages of a prompt by their standard deviation, and learns nothing from prompts
whose responses all earned the same. We read steps 21 to 30 and open the published rewards last.
"""
from __future__ import annotations

import io
import sys

import numpy as np
import pyarrow
import pyarrow.parquet as parquet

import logcheck as lc
from logcheck.hub import Model, address, fetch

LOG = "datasets/ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts"
LOG_REVISION = "85924b2b30fd6b62c9d33adf02fcc9cff1682087"
CHECKPOINTS = {10: "12103ab8f76190722cc0e9c8036c8ab3fa4d3ba5",
               20: "aff13a772d0c0779155cf72af2f062a5a3563412",
               30: "8a9f54dbaf47ddf60a4bfaad61626d860aa2b039"}
VOCAB = 151936


def read_step(step: int, views: list[lc.TokensInView], tools: bool) -> tuple:
    """One step of the public log -> own tokens, tool output (if wanted), rewards.

    The texts are shown to the views and forgotten.
    """
    data, _ = fetch(address(LOG, f"data/step_{step:05d}.parquet", LOG_REVISION))
    file = parquet.ParquetFile(io.BytesIO(data))

    def column(name: str) -> pyarrow.Array:
        return file.read(columns=[name])[name].combine_chunks()

    def lists(name: str, kind: type) -> list[np.ndarray]:
        flat = column(name)
        values, start = flat.values.to_numpy(zero_copy_only=False), flat.offsets.to_numpy()
        return np.split(values.astype(kind), start[1:-1])

    prompt, reward = column("group_uid").to_pylist(), column("score").to_numpy().astype(float)
    questions = lists("prompt_token_ids", np.int32)
    responses, loss = lists("response_token_ids", np.int32), lists("response_loss_mask", bool)
    logprobs = lists("rollout_log_probs", np.float32)
    for question, tokens, on in zip(questions, responses, loss):
        last_loss = len(question) + np.flatnonzero(on)[-1] if on.any() else None
        for view in views:
            view.add(step, np.concatenate([question, tokens]), last_loss)
    steps = np.full(len(prompt), step)
    own = lc.Responses.from_tokens(steps, prompt, [t[m] for t, m in zip(responses, loss)],
                                   [p[m] for p, m in zip(logprobs, loss)], VOCAB)
    others = [t[~m] if tools else [] for t, m in zip(responses, loss)]
    return own, lc.Responses.from_tokens(steps, prompt, others, None, VOCAB), reward


def read_log(first: int, last: int, without: int) -> tuple:
    """Steps 1 to `last`. The early ones are needed for the momentum and for tokens seen before."""
    view, gap = lc.TokensInView(VOCAB), lc.TokensInView(VOCAB)
    own, tools, reward = [], [], []
    for step in range(1, last + 1):
        views = [view] if step == without else [view, gap]
        for parts, part in zip((own, tools, reward), read_step(step, views, step > first - 10)):
            parts.append(part)
        print(f"\rlog of step {step} of {last}", end="", flush=True)
    return lc.Responses.join(own), lc.Responses.join(tools), np.concatenate(reward), view, gap


def main(first: int = 20) -> None:
    pyarrow.set_memory_pool(pyarrow.system_memory_pool())      # gives memory back at once
    last, without = first + 10, first + 5
    log, tools, reward, view, gap = read_log(first, last, without)

    old, new = (Model(f"ftajwar/step_{s}_uniagent", CHECKPOINTS[s]) for s in (first, last))
    heads = [model.rows("lm_head.weight") for model in (old, new)]
    # the direction comes from the rows of 16,384 frequent tokens, then one pass over all rows
    frequent = slice(0, 16384)
    direction = lc.reading_direction(*(h[frequent] for h in heads), log.counts.sum(0)[frequent])
    change = lc.row_change(*heads, direction)
    changed = lc.changed_rows(*(m.rows("model.embed_tokens.weight") for m in (old, new)))
    settings = dict(first=first, last=last, updates_per_step=4, loss_per_response=True)
    reading = lc.read_full(log, change, **settings)
    print(f"\n\nReading of steps {first + 1} to {last}: {reading}")

    # from here on the published rewards are open
    print(f"\nRewards: {lc.fits(reading, reward)}")
    one_bit = lc.read_full(log, lc.RowChange(change.up > 0), **settings)
    print(f"\nThe same from one bit per row (19 kB): {lc.fits(one_bit, reward)}")
    long = log.length > np.median(log.length)
    print(f"\nLong responses: {lc.hidden(reading, reward, long, divide_by_std=True)}")
    parts = {"own tokens": log.counts, "tool output": tools.counts}
    print(f"\nLoss mask: {lc.mask(reading, parts, reward, unit='own tokens')}")

    solved, tried = (np.bincount(log.group, w)[log.group] for w in (reward, None))
    claimed = (solved > 0) & (solved < tried) & (log.length > 0)
    states = lc.trained(changed, view, first, last, claimed)
    print(f"\nTrained on: {states}")
    print("Changed rows of responses that should be trained on: %d of %d" % states.rows(claimed))
    print("Changed rows of all other responses: %d of %d" % states.rows(~claimed))
    print(f"\nComplete log: {lc.missing(changed, view, first, last)}")
    print(f"\nLog without step {without}: {lc.missing(changed, gap, first, last)}")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
