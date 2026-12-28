"""Single tensors out of large public safetensors files on Hugging Face, over range requests, with pauses when the server asks for them.

A module; full.py uses it. Nothing is executed and nothing whole is fetched. The revision is always given by the caller."""

import json
import struct
import time
import urllib.error
import urllib.request

import numpy as np

HUB = "https://huggingface.co/"


def get(url, first=None, last=None, tries=8):
    """The bytes from `first` up to, not including, `last`; or everything."""
    head, wait = {"User-Agent": "python-client"} | ({"Range": f"bytes={first}-{last - 1}"} if last else {}), 3
    for _ in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=90) as r:
                got = r.read()
            if last is None or len(got) == last - first:
                return got
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404, 416):
                raise
            wait *= 1 if e.code != 429 else 2
        except OSError:
            pass
        time.sleep(wait)
        wait *= 2
    raise OSError(f"gave up on {url[:120]}")


def numbers(raw, kind):
    if kind == "BF16":
        return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)
    return np.frombuffer(raw, {"F32": "<f4", "F16": "<f2"}[kind]).astype(np.float32)


class Tensors:
    """names -> arrays (float32) of one safetensors file"""

    def __init__(self, repo, file, revision="main"):
        self.url = f"{HUB}{repo}/resolve/{revision}/{file}"
        n = struct.unpack("<Q", get(self.url, 0, 8))[0]
        self.head, self.start = json.loads(get(self.url, 8, 8 + n)), 8 + n

    def __getitem__(self, name):
        x = self.head[name]
        a, b = x["data_offsets"]
        return numbers(get(self.url, self.start + a, self.start + b), x["dtype"]).reshape(x["shape"])

    def rows(self, name, which, together=2048):
        """Only some rows of a large matrix, in their order."""
        x = self.head[name]
        (n, wide), (a, b), out = x["shape"], x["data_offsets"], np.zeros((len(which), x["shape"][1]), np.float32)
        size = (b - a) // n
        for i in range(0, n, together):
            mine = np.flatnonzero((which >= i) & (which < i + together))
            if len(mine):
                raw = get(self.url, self.start + a + i * size, self.start + a + min(n, i + together) * size)
                out[mine] = numbers(raw, x["dtype"]).reshape(-1, wide)[which[mine] - i]
        return out


def index(repo, revision="main"):
    """{tensor: file} of a large model"""
    return json.loads(get(f"{HUB}{repo}/resolve/{revision}/model.safetensors.index.json"))["weight_map"]
