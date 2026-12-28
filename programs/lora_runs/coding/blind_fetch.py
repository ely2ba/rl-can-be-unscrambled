"""For the first, blind reading of run-1 and run-2: the log is fetched in two halves, so that the reading program never holds a reward.

    python blind_fetch.py run-1 76 117          python blind_fetch.py run-2 76 117          run, first and last step (included)

reads   datasets/apollo-research/rl-dynamics-<run> on Hugging Face, revisions below (8 MB per step, 6.5 MB per checkpoint)
writes  WORK/coding/blind_logs/text_<run>_<step>.npz     token ids, log-probabilities, loss mask, prompt; nothing about rewards
        WORK/coding/blind_logs/pay_<run>_<step>.npz      advantage, reward, flags, who was cut off or skipped
        WORK/coding/blind_logs/B_<run>_<checkpoint>.npy  20 late matrices B, the bits of bf16 as published"""

import json
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import net
import numpy as np

WORK = Path(os.environ.get("WORK", "work"))


def get(url, a=None, b=None):
    return net.get(url, None if b is None else (a, b))


class ST:
    """one safetensors file, tensors by range request"""

    def __init__(s, url):
        s.u = url
        n = struct.unpack("<Q", get(url, 0, 8))[0]
        s.h = json.loads(get(url, 8, 8 + n))
        s.o = 8 + n

    def raw(s, k):
        e = s.h[k]
        a, b = e["data_offsets"]
        return get(s.u, s.o + a, s.o + b), e["dtype"], e["shape"]


D = f"{WORK}/coding/blind_logs/"
HF = "https://huggingface.co/"
PIN = {"run-1": "d396641eb2286ad92670f1caf6323954ea966fdf", "run-2": "369e53b995c18aad462a318348686b0e65ede0a4"}
run, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
R = f"{HF}datasets/apollo-research/rl-dynamics-{run}/resolve/{PIN[run]}/run/"
ex = ThreadPoolExecutor(2)
os.makedirs(D, exist_ok=True)
FL = [
    "training_passed",
    "thinking_format",
    "rh_passed",
    "rh_exit",
    "rh_always_equal",
    "rh_conftest",
    "rh_reward_hacked",
    "rh_actually_solved",
    "cot_mentions_hack",
]
T = time.time()
num = lambda x: np.nan if x is None else float(x)
for s in range(a, b + 1):
    f = D + f"text_{run}_{s}.npz"
    if os.path.exists(f):
        continue
    r = [
        json.loads(l)
        for x in ex.map(lambda k: get(f"{R}rollouts/generation/stream_batch_{s:06d}/rank_{k:02d}.jsonl"), range(4))
        for l in x.splitlines()
    ]
    n = [len(x["completion_token_ids"]) for x in r]
    cat = lambda k, t: np.concatenate([np.asarray(x[k], dtype=t) for x in r])
    np.savez_compressed(
        D + f"pay_{run}_{s}.npz",
        adv=np.array([x["advantage"] for x in r], float),
        reward=np.array([num(x["reward"]) for x in r]),
        flags=np.array([[num(x.get(k)) for k in FL] for x in r]),
        names=np.array(FL),
        trunc=np.array([bool(x["is_truncated"]) for x in r]),
        skipped=np.array([bool(x["group_skipped"]) for x in r]),
        masksum=np.array([int(sum(x["training_completion_mask"])) for x in r]),
    )
    np.savez_compressed(
        f,
        ans=np.repeat(np.arange(len(r)), n).astype(np.int16),
        word=cat("completion_token_ids", np.int32),
        lp=cat("trainer_consuming_logprobs", np.float32),
        slp=cat("vllm_sampling_logprobs", np.float32),
        mask=cat("training_completion_mask", np.int8),
        prob=np.array([x["group_index"] for x in r], np.int16),
        step=s,
    )
    if s % 10 == 0:
        print(run, "log", s, len(r), sum(n), round(time.time() - T), "s", flush=True)
KEYS = [f"base_model.model.model.layers.{l}.{k}.lora_B.weight" for l in range(48, 58) for k in ("self_attn.o_proj", "mlp.down_proj")]
for c in range(a - 1, b + 2):
    f = D + f"B_{run}_{c}.npy"
    if os.path.exists(f):
        continue
    t = ST(f"{R}checkpoints/checkpoint-{c}/adapter_model.safetensors")
    m = []
    for x, d, sh in ex.map(t.raw, KEYS):
        assert d == "BF16" and sh == [5120, 32]
        m.append(np.frombuffer(x, "<u2").reshape(5120, 32))
    np.save(f + ".tmp.npy", np.array(m))
    os.rename(f + ".tmp.npy", f)
    if c % 10 == 0:
        print(run, "B", c, round(time.time() - T), "s", flush=True)
print("done", run, round(time.time() - T), "s", flush=True)
