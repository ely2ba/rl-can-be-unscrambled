"""Eight steps of a public 32B run that was trained with LoRA ("Coding-32B" in the paper).

    python examples/coding32.py            # 1.2 GB of traffic, 2 to 3 minutes, nothing on disk

OLMo 3.1 32B learns to program (runs of Apollo Research): 4 prompts with 16 responses per step, and
the adapter is saved after every step. Batch s turns checkpoint s into checkpoint s + 1. We read
eight steps without any reward, settle the one open sign with the rewards of the first of them, and
compare the other seven with the published rewards. Then we do the same from 640 bytes per step.
"""
from __future__ import annotations

import json
import tempfile

import numpy as np

import logcheck as lc
from logcheck.hub import Model, TensorFile, address, fetch

RUN = "datasets/apollo-research/rl-dynamics-run-1"
RUN_REVISION = "d396641eb2286ad92670f1caf6323954ea966fdf"
START = "allenai/Olmo-3.1-32B-Instruct-SFT"
START_REVISION = "152782ecc41a86c5cbe3fb6afa68bd90934de48a"
VOCAB, BATCHES = 100278, range(100, 108)
# Late matrices that write into the residual stream, and the normalization layer behind each. The
# paper uses the layers 48 to 57; these four give the same result with fewer requests.
WRITERS = {f"model.layers.{n}.{matrix}": f"model.layers.{n}.{norm}.weight" for n in range(54, 58)
           for matrix, norm in (("self_attn.o_proj", "post_attention_layernorm"),
                                ("mlp.down_proj", "post_feedforward_layernorm"))}


def read_batch(batch: int) -> tuple[lc.Responses, np.ndarray, np.ndarray]:
    """The responses of one step, their published advantages, and whether they passed the tests"""
    rows = []
    for rank in range(4):
        file = f"run/rollouts/generation/stream_batch_{batch:06d}/rank_{rank:02d}.jsonl"
        data, _ = fetch(address(RUN, file, RUN_REVISION))
        rows += [json.loads(line) for line in data.splitlines()]
    tokens, logprobs = [], []
    for row in rows:
        loss = np.array(row["training_completion_mask"]) > 0
        tokens.append(np.array(row["completion_token_ids"])[loss])
        logprobs.append(np.array(row["trainer_consuming_logprobs"], float)[loss])
    log = lc.Responses.from_tokens([batch + 1] * len(rows), [row["group_index"] for row in rows],
                                   tokens, logprobs, VOCAB)
    return (log, np.array([row["advantage"] for row in rows], float),
            np.array([row["training_passed"] for row in rows], float))


def adapter(checkpoint: int) -> np.ndarray:
    """[K, 5120, 32] factor B of the late matrices in one checkpoint"""
    file = TensorFile(RUN, f"run/checkpoints/checkpoint-{checkpoint}/adapter_model.safetensors",
                      RUN_REVISION)
    return np.stack([file[f"base_model.model.{name}.lora_B.weight"] for name in WRITERS])


def main() -> None:
    logs, advantage, passed = zip(*(read_batch(batch) for batch in BATCHES))
    log, advantage, passed = lc.Responses.join(logs), np.hstack(advantage), np.hstack(passed)
    start = Model(START, START_REVISION)
    norms = np.stack([start[name] for name in WRITERS.values()])[..., None]           # [K, 5120, 1]
    factors = {s: adapter(s) * norms for s in range(BATCHES[0] - 1, BATCHES[-1] + 2)}
    print("Logs and adapters are here; now the output matrix, block by block.", flush=True)
    output_rows = start.rows("lm_head.weight").pick(log.used()) * start["model.norm.weight"]
    reading = lc.read_lora(log, output_rows, factors)
    print(reading)

    # from here on the published rewards are open: those of the first step settle the sign
    first = log.step == log.step.min()
    reading = reading.orient(advantage, where=first)
    other_steps, other_tests = (np.where(first, np.nan, x) for x in (advantage, passed))

    def pairs(reading: lc.Reading, reward: np.ndarray) -> str:
        fit = lc.fits(reading, reward)
        return f"{fit.right:.1%} of {fit.pairs} pairs (forecast {fit.expected:.1%})"

    print(f"\n{lc.fits(reading, other_steps)}")
    print(f"\nPassed the tests against failed: {pairs(reading, other_tests)}")

    with tempfile.TemporaryDirectory() as folder:              # what a trainer would have kept
        keeper = lc.Keeper(folder)
        for step, factor in factors.items():
            keeper.lora(step, factor[-1])
        signs = lc.load_signs(folder)
    small = lc.read_lora(log, output_rows, signs=signs).orient(advantage, where=first)
    print(f"\nFrom {len(signs[step]) // 8} bytes per step: {pairs(small, other_steps)}")


if __name__ == "__main__":
    main()
