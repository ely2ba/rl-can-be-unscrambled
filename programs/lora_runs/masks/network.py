"""The 32B network of the Coding-32B runs, one layer after the other from the network: norms, positions, and the matrices of a layer with the
adapter of a checkpoint. A module, used by gradient.py."""

import json
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from remote import Remote, patient

START, REVISION = "allenai/Olmo-3.1-32B-Instruct-SFT", "152782ecc41a86c5cbe3fb6afa68bd90934de48a"
HALF = torch.bfloat16
DEV = torch.device("cuda" if torch.cuda.is_available() and not os.environ.get("NO_CARD") else "cpu")
BASE = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
    "self_attn.q_norm",
    "self_attn.k_norm",
    "post_attention_layernorm",
    "post_feedforward_layernorm",
)


def rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def speeds(c):
    """(speed of each pair of numbers, factor) plain and stretched."""
    head, theta, rope = c["hidden_size"] // c["num_attention_heads"], c["rope_theta"], c["rope_scaling"]
    place = lambda turns: head * math.log(rope["original_max_position_embeddings"] / (turns * 2 * math.pi)) / (2 * math.log(theta))
    low, high = max(math.floor(place(rope["beta_fast"])), 0), min(math.ceil(place(rope["beta_slow"])), head - 1)
    plain = theta ** (-np.arange(0, head, 2) / head)
    slow = np.clip((np.arange(head // 2) - low) / max(high - low, 0.001), 0, 1)
    return (torch.tensor(plain, dtype=torch.float32), 1.0), (
        torch.tensor(plain / rope["factor"] * slow + plain * (1 - slow), dtype=torch.float32),
        rope["attention_factor"],
    )


def turn(x, at, how):
    speed, factor = how
    angle = at[:, None] * speed.to(at.device)
    cos, sin = angle.cos() * factor, angle.sin() * factor
    a, b = x.chunk(2, -1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], -1)


def lay(text):
    """One row of words for a question and its answers: (words, places, who sees whom, [(first, last, where it begins in the question) of every answer])."""
    n = len(text["ask"])
    words, at, spans = list(text["ask"]), list(range(n)), []
    for s, start in zip(text["says"], text.get("from") or [n] * len(text["says"]), strict=True):
        spans.append((len(words), len(words) + len(s), start))
        words += s
        at += range(start, start + len(s))
    see = torch.ones(len(words), len(words), dtype=torch.bool).tril()
    for a, b, start in spans:
        see[a:b, start:a] = False
    return torch.tensor(words), torch.tensor(at, dtype=torch.float32), see, spans


class Layers:
    """The start model and the runs, layer by layer, the next one while the present one works."""

    def __init__(self, names, config=None, files=None, runs=None):
        self.config = config
        if files is None:
            import requests

            get = lambda f: patient(requests.Session(), f"https://huggingface.co/{START}/resolve/{REVISION}/{f}", timeout=60).json()
            self.config, self.map = get("config.json"), get("model.safetensors.index.json")["weight_map"]
            with ThreadPoolExecutor(8) as pool:
                shards = sorted(set(self.map.values()))
                files = dict(zip(shards, pool.map(lambda f: Remote(START, f, REVISION), shards)))
        else:
            self.map = {k: f for f, r in files.items() for k in r.head}
        self.files = files
        with ThreadPoolExecutor(8) as pool:
            self.runs = dict(zip(names, pool.map(lambda n: runs[n], names)))
            self.scale = dict.fromkeys(names, 1.0)  # lora_alpha / rank of these runs
        self.pool = ThreadPoolExecutor(24)

    def one(self, name):
        return self.files[self.map[name]].tensors([name])[name]

    def base(self, n):
        ready = lambda m: torch.from_numpy(self.one(f"model.layers.{n}.{m}.weight")).to(DEV, torch.float32 if "norm" in m else HALF)
        jobs = {m: self.pool.submit(ready, m) for m in BASE}
        return {m: j.result() for m, j in jobs.items()}

    def changes(self, n):
        """{run: what `pair` reads}"""
        jobs = {name: self.pool.submit(r.raw, n) for name, r in self.runs.items()}
        return {name: (j.result(), self.scale[name]) for name, j in jobs.items()}


MODULES = ("mlp.down_proj", "mlp.gate_proj", "mlp.up_proj", "self_attn.k_proj", "self_attn.o_proj", "self_attn.q_proj", "self_attn.v_proj")
KEY = "base_model.model.model.layers.{}.{}.lora_{}.weight"


def pair(run, layer, module):
    """(A, B) of one matrix of a run in 32 bit, scaled so that its change is B A. None if the run left this matrix alone."""
    file, scale = run
    if (k := KEY.format(layer, module, "A")) not in file:
        return None
    full = lambda x: (
        (x[0].view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        if x[1] == "BF16"
        else x[0].view({"F32": np.float32, "F16": np.float16}[x[1]]).astype(np.float32)
    ).reshape(x[2])
    return full(file[k]), full(file[KEY.format(layer, module, "B")]) * scale
