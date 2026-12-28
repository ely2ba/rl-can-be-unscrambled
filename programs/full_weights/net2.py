"""A small download helper: parts of public files on Hugging Face by byte range, at fixed revisions (full_pins.json), with growing pauses.

Nothing is executed and nothing whole is fetched. A module, used by the other programs of this folder; full.py has its own, hub.py."""

import json
import struct
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

HF = "https://huggingface.co/"
PINS = json.loads((Path(__file__).resolve().parent / "full_pins.json").read_text())


def address(repo, file):
    """the address of a file in the revision that we read"""
    return f"{HF}{repo}/resolve/{PINS[repo]}/{file}"


def get(url, a=None, b=None, tries=9):
    """the bytes a up to, not including, b of a file; or all of it"""
    head, pause = {"User-Agent": "python-client"}, 2
    if b is not None:
        head["Range"] = f"bytes={a}-{b - 1}"
    for _ in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=75) as r:
                x = r.read()
            if b is None or len(x) == b - a:
                return x
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 404, 416):
                raise
            if e.code == 429:
                pause = max(pause * 2, 20)
        except (OSError, EOFError):
            pass
        except Exception as e:
            if "IncompleteRead" not in repr(e):
                raise
        time.sleep(pause)
        pause *= 2
    raise OSError("gave up " + url[-80:])


class Table:
    """one matrix of 16-bit numbers (bf16) of a saved model: rows(i, j) -> array of uint16"""

    def __init__(self, repo, name, folder=""):
        folder += "/" if folder else ""
        files = json.loads(get(address(repo, f"{folder}model.safetensors.index.json")))["weight_map"]
        self.url = address(repo, folder + files[name])
        n = struct.unpack("<Q", get(self.url, 0, 8))[0]
        entry = json.loads(get(self.url, 8, 8 + n))[name]
        assert entry["dtype"] == "BF16", entry
        self.shape, self.start = entry["shape"], 8 + n + entry["data_offsets"][0]

    def rows(self, i, j):
        wide = self.shape[1] * 2
        return np.frombuffer(get(self.url, self.start + i * wide, self.start + j * wide), np.uint16).reshape(j - i, self.shape[1])


def bf(u):
    """bf16, stored as uint16 -> float32"""
    return (u.astype(np.uint32) << 16).view(np.float32)


def step_exp(u):
    """exponent e of the distance 2^e between neighbouring bf16 numbers at this value"""
    e = ((u >> 7) & 255).astype(np.int16)
    return np.where(e == 0, -126, e - 127) - 7
