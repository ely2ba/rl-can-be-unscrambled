"""Files and parts of files from Hugging Face: one request at a time with a pause, Retry-After honoured, nothing executed. Every request is noted in <work>/requests.log."""
import http.client
import json
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

HUB, PAUSE = "https://huggingface.co/", 2.2
note = [None]                                                              # file for the notes, set by get.py


class Gone(Exception):
    """the server says that this file is not to be had"""
    def __init__(s, code, what):
        super().__init__(f"HTTP {code} for {what}")
        s.code = code


def _note(*a):
    if note[0]:
        with open(note[0], "a") as f:
            f.write(time.strftime("%d %H:%M:%S ", time.gmtime()) + " ".join(map(str, a)) + "\n")


def get(repo, revision, file, first=None, last=None, tries=12):
    """the bytes first .. last - 1 of a file, or all of it. Gone: the server has refused it three times; a transfer that is cut off, a pause that is asked for and every other error are tried again"""
    url, wait, refused = f"{HUB}{repo}/resolve/{revision}/{urllib.parse.quote(file)}", 10, 0
    head = {"User-Agent": "python-client", "Accept-Encoding": "identity", **({"Range": f"bytes={first}-{last - 1}"} if last else {})}
    for _ in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=120) as r:
                raw, size = r.read(), r.headers.get("Content-Length")
            if (last and len(raw) == last - first) or (not last and (size is None or int(size) == len(raw))):
                _note(r.status, len(raw), url, first or 0, "from", urllib.parse.urlsplit(r.geturl()).hostname)
                time.sleep(PAUSE)
                return raw
            _note("short", len(raw), url)
        except urllib.error.HTTPError as e:
            _note("HTTP", e.code, "retry after", e.headers.get("Retry-After"), url)
            refused += e.code in (400, 401, 403, 404, 410, 416)
            if refused == 3:
                raise Gone(e.code, f"{repo} {file}")
            after = e.headers.get("Retry-After")
            if after and after.isdigit():
                wait = max(wait, int(after) + 2)
        except (OSError, http.client.HTTPException) as e:
            _note("error", type(e).__name__, url)
        time.sleep(min(wait, 330))
        wait = min(wait * 2, 300)
    raise OSError(f"gave up on {repo} {file}")


def header(repo, revision, file, guess=1 << 17):
    """names, types, shapes and places of the matrices in a safetensors file; first byte of the numbers"""
    raw = get(repo, revision, file, 0, guess)
    n = struct.unpack("<Q", raw[:8])[0]
    if 8 + n > len(raw):
        raw += get(repo, revision, file, len(raw), 8 + n)
    return {k: v for k, v in json.loads(raw[8:8 + n]).items() if k != "__metadata__"}, 8 + n


def matrix(repo, revision, file, name, known=None, rows=None):
    """one matrix as float32, or its rows from .. to - 1"""
    head, start = known or header(repo, revision, file)
    (a, b), kind, (n, *rest) = head[name]["data_offsets"], head[name]["dtype"], head[name]["shape"]
    first, last = rows or (0, n)
    a, b = a + first * ((b - a) // n), a + last * ((b - a) // n)
    raw = get(repo, revision, file, start + a, start + b)
    x = (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32) if kind == "BF16" else np.frombuffer(raw, {"F32": "<f4", "F16": "<f2"}[kind]).astype(np.float32)
    return x.reshape(last - first, *rest)


def size_of(folder):
    """megabytes on the disk"""
    return sum(f.stat().st_size for f in Path(folder).rglob("*") if f.is_file()) / 1e6
