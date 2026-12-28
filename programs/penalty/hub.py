"""Files and single tensors of the public runs, at fixed revisions, with pauses when the server asks for them. Nothing is
executed, no model is loaded, and of the large files only the bytes that are needed are fetched. Imported by the others."""

import json
import struct
import time
import urllib.error
import urllib.request

import numpy as np

HUB = "https://huggingface.co/"
RUNS = ("datasets/rlundqvist/exp14-rl-runs", "387f9e091d9f61835aae32711b33baba5742ae9f")  # logs, comparisons, adapters
SCRIPTS = ("datasets/rlundqvist/exp11-cot-leakage", "a243db3a6cb3bfce5ae39afae5b329b1f8401990")  # trainer, grader
MODEL = ("nvidia/Llama-3_3-Nemotron-Super-49B-v1", "387156d8d6868c19f3472fa607aa9bfc4f662333")  # output matrix and final norm; unchanged since October 2025
FOLDER = {  # the names of the paper's runs: v4 and v5 were cancelled, v7 and v8 are the twins, v8 with the penalty
    "v4": "fortress_v4_bcb_leak",
    "v5": "fortress_v5_bcb_leak_consistency",
    "v7": "fortress_v7_bcb_leak_gemma",
    "v8": "fortress_v8_bcb_leak_gemma_vea",
}
STEPS = {"v4": 19, "v5": 7, "v7": 52, "v8": 52}  # with a checkpoint


def link(where, file):
    repository, revision = where
    return f"{HUB}{repository}/resolve/{revision}/{file}"


def get(url, first=None, last=None, tries=8):
    """the bytes from `first` up to, not including, `last`; or everything"""
    head, wait = {"User-Agent": "python-client"}, 3
    if last:
        head["Range"] = f"bytes={first}-{last - 1}"
    for _ in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=90) as answer:
                got = answer.read()
            if last is None or len(got) == last - first:
                return got
        except urllib.error.HTTPError as error:
            if error.code in (401, 403, 404, 416):
                raise
        except OSError:
            pass
        time.sleep(wait)
        wait *= 2
    raise OSError(f"gave up on {url}")


def numbers(raw, kind):
    if kind == "BF16":
        return bfloat(np.frombuffer(raw, "<u2"))
    return np.frombuffer(raw, {"F32": "<f4", "F16": "<f2"}[kind]).astype(np.float32)


def bfloat(whole):
    """16-bit numbers as the model stores them -> float32"""
    return (whole.astype(np.uint32) << 16).view(np.float32)


class Tensors:
    """tensors of one safetensors file by name"""

    def __init__(self, where, file):
        self.url = link(where, file)
        n = struct.unpack("<Q", get(self.url, 0, 8))[0]
        self.head, self.start = json.loads(get(self.url, 8, 8 + n)), 8 + n

    def __getitem__(self, name):
        x = self.head[name]
        a, b = x["data_offsets"]
        return numbers(get(self.url, self.start + a, self.start + b), x["dtype"]).reshape(x["shape"])

    def raw_rows(self, name, which, together=2048):
        """some rows of a large matrix of 16-bit numbers, as they are stored"""
        x = self.head[name]
        (n, wide), a = x["shape"], self.start + x["data_offsets"][0]
        out = np.zeros((len(which), wide), np.uint16)
        for i in range(0, n, together):
            mine = np.flatnonzero((which >= i) & (which < i + together))
            if len(mine):
                raw = get(self.url, a + 2 * wide * i, a + 2 * wide * min(n, i + together))
                out[mine] = np.frombuffer(raw, "<u2").reshape(-1, wide)[which[mine] - i]
        return out


def model_tensors(name):
    """the file of the start model that holds a tensor"""
    files = json.loads(get(link(MODEL, "model.safetensors.index.json")))["weight_map"]
    return Tensors(MODEL, files[name])
