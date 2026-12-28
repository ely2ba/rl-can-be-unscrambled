"""Single tensors out of public safetensors files on Hugging Face, by HTTP range requests.

Nothing is executed and no large file is fetched whole. Every file is looked up on the hub once;
all further ranges go to the storage address that the hub names. Requests are spaced out, and a
server that answers "too many requests" gets the pause it asks for.

    head = Model("owner/model").rows("lm_head.weight")    # nothing is fetched yet
    head.shape, head[0:4096]                              # one request for 4,096 rows
"""
from __future__ import annotations

import json
import struct
import time
import urllib.error
import urllib.request

import numpy as np

from .rows import as_numpy

HUB = "https://huggingface.co/"
PAUSE = 0.3                                          # seconds between two requests
NUMBERS = {"F32": "<f4", "F16": "<f2", "BF16": "<u2"}
_last_request = 0.0


def address(repo: str, file: str, revision: str = "main") -> str:
    """Address of a file. Data sets are named "datasets/owner/name"."""
    return f"{HUB}{repo}/resolve/{revision}/{file}"


def fetch(url: str, first: int = 0, last: int | None = None, tries: int = 6) -> tuple[bytes, str]:
    """Bytes first ... last - 1 of a file (all of it without `last`), and where they came from."""
    global _last_request
    headers = {"User-Agent": "python-urllib"}
    if last is not None:
        headers["Range"] = f"bytes={first}-{last - 1}"
    wait = 5.0
    for _ in range(tries):
        time.sleep(max(0.0, _last_request + PAUSE - time.time()))
        _last_request = time.time()
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=90) as answer:
                data, source = answer.read(), answer.geturl()
            if last is None or len(data) == last - first:
                return data, source
        except urllib.error.HTTPError as error:
            if error.code in (400, 401, 403, 404, 416):
                raise                                # asking again would not help
            asked = error.headers.get("Retry-After", "")
            time.sleep(float(asked) if asked.isdigit() else wait)
        except OSError:                              # a lost connection: try again
            time.sleep(wait)
        wait *= 2
    raise OSError(f"no complete answer after {tries} tries: {url[:150]}")


def to_float32(data: bytes, kind: str) -> np.ndarray:
    """Raw bytes of a tensor as float32; every 16-bit number is represented exactly."""
    if kind not in NUMBERS:
        raise ValueError(f"tensors of type {kind} are not supported, only {', '.join(NUMBERS)}")
    return as_numpy(np.frombuffer(data, NUMBERS[kind]))


class RemoteRows:
    """A matrix [V, d] in a remote file that can be sliced by rows: matrix[a:b] is one request."""

    def __init__(self, file: "TensorFile", name: str):
        self.file, self.name = file, name
        self.shape = tuple(file.header[name]["shape"])

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, rows: slice) -> np.ndarray:
        first, last, _ = rows.indices(self.shape[0])
        return self.file.read(self.name, first, last).reshape(-1, *self.shape[1:])

    def pick(self, rows: np.ndarray, block: int = 8192) -> np.ndarray:
        """[k, d] the rows with these sorted numbers. The others pass by and are not kept."""
        kept = []
        for first in range(0, len(self), block):
            here = rows[(rows >= first) & (rows < first + block)] - first
            if len(here):
                kept.append(self[first:first + block][here])
        return np.concatenate(kept)


class TensorFile:
    """One safetensors file: file["name"] fetches a tensor, file.rows("name") is a lazy matrix."""

    def __init__(self, repo: str, file: str, revision: str = "main"):
        self.url = address(repo, file, revision)
        data, self.source = fetch(self.url, 0, 8)
        size = struct.unpack("<Q", data)[0]
        self.start = 8 + size
        self.header = json.loads(self._range(8, self.start))

    def _range(self, first: int, last: int) -> bytes:
        try:
            return fetch(self.source, first, last)[0]
        except urllib.error.HTTPError:               # the storage address has expired
            data, self.source = fetch(self.url, first, last)
            return data

    def read(self, name: str, first: int, last: int) -> np.ndarray:
        """Entries first ... last - 1 along the first axis, as one flat float32 array."""
        if name not in self.header:
            raise KeyError(f"{name} is not in {self.url}")
        entry = self.header[name]
        begin, end = entry["data_offsets"]
        size = (end - begin) // max(entry["shape"][0], 1)
        begin += self.start
        return to_float32(self._range(begin + first * size, begin + last * size), entry["dtype"])

    def __getitem__(self, name: str) -> np.ndarray:
        shape = self.header[name]["shape"]
        return self.read(name, 0, shape[0]).reshape(shape)

    def rows(self, name: str) -> RemoteRows:
        return RemoteRows(self, name)


class Model:
    """A model that is split into several safetensors files."""

    def __init__(self, repo: str, revision: str = "main"):
        self.repo, self.revision = repo, revision
        index = fetch(address(repo, "model.safetensors.index.json", revision))[0]
        self.where: dict[str, str] = json.loads(index)["weight_map"]
        self._files: dict[str, TensorFile] = {}

    def _file(self, name: str) -> TensorFile:
        file = self.where[name]
        if file not in self._files:
            self._files[file] = TensorFile(self.repo, file, self.revision)
        return self._files[file]

    def __getitem__(self, name: str) -> np.ndarray:
        return self._file(name)[name]

    def rows(self, name: str) -> RemoteRows:
        return self._file(name).rows(name)
