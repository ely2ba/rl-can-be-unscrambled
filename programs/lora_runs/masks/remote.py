"""Tensors out of large public files on Hugging Face, piece by piece, with patience: it waits as long as the host says. A module."""

import json
import random
import re
import threading
import time

import numpy as np
import requests

PIECE = 2**27


def whole(r, slow=1e5, grace=60, piece=2**17):
    """The body in large pieces, which is much less work than requests' own small ones. A connection that only trickles is given up, so that the next try opens a new one."""
    t0, got, many = time.time(), [], 0
    for x in r.iter_content(piece):
        got.append(x)
        many += len(x)
        if (t := time.time() - t0) > grace and many < slow * t:
            r.close()
            raise requests.ConnectionError(f"only {many} bytes in {t:.0f} s")
    r._content, r._content_consumed = b"".join(got), True
    return r


def patient(session, url, wanted=None, tries=14, signed=False, **more):
    """One GET that does not give up: it waits as long as the host says if there were too many questions from this address (which it shares with strangers), and a little longer each
    time after any other trouble. A file that does not exist is an error at once. wanted: so many bytes have to come. signed: the address runs out some day, then the answer is None."""
    for i in range(tries):
        try:
            r = whole(session.get(url, stream=True, **more))
            if r.status_code == 429:
                wait = re.search(r"t=(\d+)", r.headers.get("RateLimit", ""))
                time.sleep(min(300, int(wait[1]) if wait else 60) + 1 + 4 * random.random())
                said = "429, too many questions"
                continue
            if r.status_code in (200, 206) and wanted in (None, len(r.content)):
                return r
            said = f"{r.status_code}, {len(r.content)} bytes"
            if r.status_code in (401, 404):
                break
            if r.status_code == 403 and signed:
                return None
        except requests.RequestException as e:
            said = repr(e)[:200]
        time.sleep(min(60, 1.7**i))
    raise RuntimeError(f"{url[:200]}: {said}")


class Pieces:
    """Any file on Hugging Face, piece by piece."""

    def __init__(self, repo, file, revision="main"):
        self.repo, self.file, self.url = repo, file, f"https://huggingface.co/{repo}/resolve/{revision}/{file}"
        self.session, self.lock, self.final, self.when = requests.Session(), threading.Lock(), None, 0

    def get(self, a, b):
        """Bytes a to b. The address behind the redirect is asked for once in 25 minutes only, because the host counts such questions."""
        for _ in range(4):
            with self.lock:
                if self.final is None or time.time() - self.when > 1500:
                    self.final, self.when = patient(self.session, self.url, 1, headers={"Range": "bytes=0-0"}, timeout=60).url, time.time()
                final = self.final
            r = patient(self.session, final, b - a, signed=True, headers={"Range": f"bytes={a}-{b - 1}"}, timeout=180)
            if r is not None:
                return r.content
            self.final = None
        raise RuntimeError(f"{self.repo} {self.file} {a} {b}")


class Remote(Pieces):
    def __init__(self, repo, file="adapter_model.safetensors", revision="main"):
        super().__init__(repo, file, revision)
        size = int(np.frombuffer(self.get(0, 8), np.uint64)[0])
        self.head = {k: v for k, v in json.loads(self.get(8, 8 + size)).items() if k != "__metadata__"}
        self.base = 8 + size

    def tensors(self, names):
        """{name: array in 32 bit} of tensors that lie next to each other in the file."""
        where = [self.head[k]["data_offsets"] for k in names]
        a, b = min(x for x, _ in where), max(y for _, y in where)
        assert b - a == sum(y - x for x, y in where), "not in one piece"
        raw = b"".join(self.get(self.base + x, min(self.base + b, self.base + x + PIECE)) for x in range(a, b, PIECE))
        return {k: number(raw[x - a : y - a], self.head[k]["dtype"]).reshape(self.head[k]["shape"]) for k, (x, y) in zip(names, where)}

    def raw(self, n):
        """{name: (bytes, kind, shape)} of one layer of a LoRA file."""
        names = [k for k in self.head if f".layers.{n}." in k]
        where = [self.head[k]["data_offsets"] for k in names]
        a, b = min(x for x, _ in where), max(y for _, y in where)
        whole = np.frombuffer(self.get(self.base + a, self.base + b), np.uint8)
        return {k: (whole[x - a : y - a], self.head[k]["dtype"], self.head[k]["shape"]) for k, (x, y) in zip(names, where)}

    def layer(self, n):
        """{module.lora_A or .lora_B: array} of one layer of a LoRA file."""
        names = [k for k in self.head if f".layers.{n}." in k]
        return {k.split(f".layers.{n}.")[1].removesuffix(".weight"): v for k, v in self.tensors(names).items()} if names else {}


def number(raw, kind):
    if kind == "BF16":
        return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
    return np.frombuffer(raw, {"F32": np.float32, "F16": np.float16}[kind]).astype(np.float32, copy=False)
