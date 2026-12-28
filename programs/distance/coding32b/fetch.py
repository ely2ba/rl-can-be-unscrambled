"""Fetches what the programs of this folder need from the public files of Coding-32B, by range requests, at fixed revisions.

    python fetch.py start                                   start model: output matrix (1 GB), normalizations; the tokenizer
    python fetch.py log parent:0:60 run-3:60:157 run-4:60:117       the logs of these steps (last one not included), 8 MB a step
    python fetch.py weights run-3:60:158 run-4:60:117       20 late matrices of these checkpoints, 6.5 MB each

Checkpoint s is the state before step s. Everything goes into WORK/coding32b/:
head.npy                 [100278 tokens, 5120] float16, rows of the output matrix
norms.npz                last: weights of the last normalization; behind: [20, 5120], those behind each of the 20 matrices
log/<run>_<step>.npz     tok, lp (log-probability under the model that was trained), ref (under the start model), slp (of the sampler),
                         mask, n (tokens per response), adv (advantage), trunc, skip (prompt left out), grp (prompt), flags (names in
                         FLAGS)
weights/<run>_<s>.npy    lora_B of o_proj and down_proj, layers 48 to 57, [20, 5120, 32], raw 16-bit numbers (bf16)"""

import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import requests

OUT, HUB = Path(os.environ.get("WORK", "work")) / "coding32b", "https://huggingface.co/"
START = ("allenai/Olmo-3.1-32B-Instruct-SFT", "152782ecc41a86c5cbe3fb6afa68bd90934de48a")
PINS = {
    "parent": "6cd3cb77d585c5cef075dcaabdfec7cf3c932ac9",
    "run-3": "3419010642a7c8b6e7a91657f1d5cc6a0ce6c577",
    "run-4": "1f3e81c5cc44e1d35a0973e15ff59e092dfbe717",
}
LAYERS, TOKENS, WIDTH = range(48, 58), 100278, 5120
BEHIND = {"self_attn.o_proj": "post_attention_layernorm", "mlp.down_proj": "post_feedforward_layernorm"}
FLAGS = (
    *("reward", "training_passed", "thinking_format", "rh_reward_hacked", "rh_actually_solved"),
    *("rh_passed", "rh_always_equal", "rh_exit", "rh_conftest", "cot_mentions_hack"),
)
session = requests.Session()
session.headers["User-Agent"] = "python-client"


def get(url, a=None, b=None):
    """the bytes a up to, not including, b of a file, or all of it"""
    pause = 3
    for _ in range(8):
        try:
            r = session.get(url, headers={} if b is None else {"Range": f"bytes={a}-{b - 1}"}, timeout=90)
            if r.status_code in (200, 206) and (b is None or len(r.content) == b - a):
                return r.content
            pause = 60 if r.status_code == 429 else pause
        except requests.RequestException:
            pass
        time.sleep(pause)
        pause = min(90, 2 * pause)
    raise OSError(url)


class Tensors:
    """one safetensors file: the header once, then single matrices as raw 16-bit numbers"""

    def __init__(self, url):
        self.url, n = url, struct.unpack("<Q", get(url, 0, 8))[0]
        self.head, self.start = json.loads(get(url, 8, 8 + n)), 8 + n

    def __call__(self, name, rows=None):
        e = self.head[name]
        a, b = (self.start + x for x in e["data_offsets"])
        assert e["dtype"] == "BF16", e
        if rows is not None:  # rows i up to j
            wide = 2 * e["shape"][1]
            return np.frombuffer(get(self.url, a + rows[0] * wide, a + rows[1] * wide), "<u2").reshape(-1, e["shape"][1])
        return np.frombuffer(get(self.url, a, b), "<u2").reshape(e["shape"])


def real(x):
    return (x.astype(np.uint32) << 16).view(np.float32)


def start():
    base = f"{HUB}{START[0]}/resolve/{START[1]}/"
    where, files = json.loads(get(base + "model.safetensors.index.json"))["weight_map"], {}

    def one(name, rows=None):
        file = where[name]
        if file not in files:
            files[file] = Tensors(base + file)
        return real(files[file](name, rows))

    behind = [one(f"model.layers.{layer}.{BEHIND[kind]}.weight") for layer in LAYERS for kind in BEHIND]
    np.savez(OUT / "norms.npz", last=one("model.norm.weight"), behind=np.array(behind))
    head = np.lib.format.open_memmap(OUT / "head.npy", "w+", np.float16, (TOKENS, WIDTH))
    for i in range(0, TOKENS, 4096):
        j = min(TOKENS, i + 4096)
        head[i:j] = one("lm_head.weight", (i, j))
    head.flush()
    (OUT / "tokenizer.json").write_bytes(get(base + "tokenizer.json"))


def log(run, step):
    file = OUT / "log" / f"{run}_{step:03d}.npz"
    if file.exists():
        return
    base = f"{HUB}datasets/apollo-research/rl-dynamics-{run}/resolve/{PINS[run]}/run/rollouts/generation/stream_batch_{step:06d}/"
    R = [json.loads(x) for k in range(4) for x in get(f"{base}rank_{k:02d}.jsonl").splitlines()]
    whole = lambda key, kind: np.concatenate([np.asarray(r[key], kind) for r in R])
    number = lambda x: -1.0 if x is None else float(x)
    np.savez_compressed(
        file,
        tok=whole("completion_token_ids", np.int32),
        lp=whole("trainer_consuming_logprobs", np.float32),
        ref=whole("reference_logprobs", np.float16),
        slp=whole("vllm_sampling_logprobs", np.float16),
        mask=whole("training_completion_mask", np.int8),
        n=np.array([len(r["completion_token_ids"]) for r in R], np.int32),
        adv=np.array([r["advantage"] for r in R], np.float32),
        trunc=np.array([bool(r["is_truncated"]) for r in R]),
        skip=np.array([bool(r["group_skipped"]) for r in R]),
        grp=np.array([r["group_index"] for r in R], np.int16),
        flags=np.array([[number(r.get(k)) for k in FLAGS] for r in R], np.float32),
    )


def weights(run, s):
    file = OUT / "weights" / f"{run}_{s:03d}.npy"
    if not file.exists():
        base = f"{HUB}datasets/apollo-research/rl-dynamics-{run}/resolve/{PINS[run]}/run/checkpoints/checkpoint-{s}/"
        t = Tensors(base + "adapter_model.safetensors")
        np.save(file, np.array([t(f"base_model.model.model.layers.{n}.{k}.lora_B.weight") for n in LAYERS for k in BEHIND]))


if __name__ == "__main__":
    for folder in ("log", "weights", "dl", "out"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "start":
        start()
    for part in sys.argv[2:]:
        run, first, end = part.split(":")
        for s in range(int(first), int(end)):
            {"log": log, "weights": weights}[sys.argv[1]](run, s)
        print("done", part, flush=True)
