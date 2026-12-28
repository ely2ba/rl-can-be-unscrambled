"""Public files of Hugging Face over plain HTTPS: single tensors of large safetensors files, single byte ranges, whole small files.

A module; the other programs import it. A broken line is taken up where it broke, and a busy host is asked again after the pause
that it asks for. Nothing is unpickled. No account is needed: all files used here are open to everybody.
    small      a small file, in memory              tree    the names of the files in a folder of a public data set
    whole      a file of some hundred megabytes, to the disk
    model      the tensors of a large model, one after the other, in 16 bits; kept on the disk for a second start"""

import json
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

HUB, NAME = "https://huggingface.co/", {"User-Agent": "python-client"}
PAUSE = 2.5  # seconds after every small file: the host lets some twenty requests a minute through


class Stay(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):  # we want to see the address behind the file, not to go there
        return None


def pause(e: OSError, wait: float) -> float:
    """Seconds until the next try: what the host asks for, or `wait`. Raises again what waiting does not cure."""
    code = getattr(e, "code", 0)
    if code in (401, 404, 416):
        raise e
    rest = (e.headers.get("Retry-After") or "") if code == 429 else ""
    return int(rest) + 1 if rest.isdigit() else wait


def patient(ask: Callable[[], bytes], tries: int = 8) -> bytes:
    """Asks again after a pause if the host is busy or the line breaks"""
    for k in range(1, tries):
        try:
            return ask()
        except OSError as e:
            rest = pause(e, 2**k)
            print(f"   {type(e).__name__} {getattr(e, 'code', e)}, again in {rest} s", flush=True)
            time.sleep(rest)
    return ask()


class Remote:
    """One file. The address behind the public one is asked for once and used for all ranges, until it grows old."""

    def __init__(self, repo: str, file: str, revision: str) -> None:
        self.url, self.real, self.when, self.lock = f"{HUB}{repo}/resolve/{revision}/{file}", "", 0.0, threading.Lock()

    def address(self) -> str:
        with self.lock:
            if time.time() - self.when > 2400 or not self.real:
                try:
                    urllib.request.build_opener(Stay).open(
                        urllib.request.Request(self.url, headers=NAME | {"Range": "bytes=0-0"}), timeout=60
                    ).close()
                    self.real = self.url
                except urllib.error.HTTPError as e:
                    if e.code not in (301, 302, 303, 307, 308):
                        raise
                    self.real = urllib.parse.urljoin(self.url, e.headers["Location"])
                self.when = time.time()
            return self.real

    def size(self) -> int:
        def ask() -> int:
            with urllib.request.urlopen(urllib.request.Request(self.address(), headers=NAME | {"Range": "bytes=0-0"}), timeout=60) as r:
                return int(r.headers["Content-Range"].split("/")[1])

        return patient(ask)

    def read(self, first: int, last: int, tries: int = 12) -> bytearray:
        """The bytes first .. last - 1. Gives up after so many failures without a single new byte"""
        out, got, wait, left, real = bytearray(last - first), 0, 2, tries, ""
        while got < last - first:
            try:
                real = self.address()
                ask = urllib.request.Request(real, headers=NAME | {"Range": f"bytes={first + got}-{last - 1}"})
                with urllib.request.urlopen(ask, timeout=60) as r:
                    if r.status != 206 and (first, last) != (0, int(r.headers.get("Content-Length", -1))):
                        raise OSError("the host does not know ranges")
                    while more := r.readinto(memoryview(out)[got : got + 2**22]):
                        got, wait, left = got + more, 2, tries
                    if got < last - first:
                        raise OSError("the reply ended too early")
            except OSError as e:
                left -= 1
                if left < 0:
                    raise
                rest = pause(e, wait)
                print(f"   {self.url[-60:]}: {type(e).__name__} {getattr(e, 'code', e)}, again in {rest} s", flush=True)
                time.sleep(rest)
                wait = min(2 * wait, 120)
                if getattr(e, "code", 0) in (400, 403) and self.real == real:
                    self.real = ""  # the address grew old: ask for a new one
        return out


class Tensors:
    """names -> tensors of one safetensors file, far or on the disk"""

    def __init__(self, source: Remote | Path) -> None:
        self.source = source
        n = struct.unpack("<Q", self.raw(0, 8))[0]
        self.head, self.start = {k: v for k, v in json.loads(bytes(self.raw(8, 8 + n))).items() if k != "__metadata__"}, 8 + n

    def raw(self, a: int, b: int) -> bytearray:
        if isinstance(self.source, Remote):
            return self.source.read(a, b)
        with open(self.source, "rb") as f:
            f.seek(a)
            return bytearray(f.read(b - a))

    def __getitem__(self, name: str) -> torch.Tensor:
        """In 16 bits (bfloat16) whatever the file holds"""
        x = self.head[name]
        a, b = x["data_offsets"]
        kind = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}[x["dtype"]]
        return torch.frombuffer(self.raw(self.start + a, self.start + b), dtype=kind).reshape(x["shape"]).to(torch.bfloat16)


def small(repo: str, file: str, revision: str) -> bytes:
    """repo: owner/name of a model, or datasets/owner/name"""

    def ask() -> bytes:
        url = f"{HUB}{repo}/resolve/{revision}/{urllib.parse.quote(file)}"
        with urllib.request.urlopen(urllib.request.Request(url, headers=NAME), timeout=90) as r:
            return r.read()

    out = patient(ask, 12)
    time.sleep(PAUSE)
    return out


def tree(repo: str, folder: str, revision: str) -> list[dict]:
    """What lies in a folder of a public data set, page after page"""
    url, out = f"{HUB}api/{repo}/tree/{revision}/{folder}?expand=false", []

    def ask() -> tuple[bytes, str]:
        with urllib.request.urlopen(urllib.request.Request(url, headers=NAME), timeout=90) as r:
            return r.read(), r.headers.get("Link") or ""

    while url:
        body, link = patient(ask, 12)
        out += json.loads(body)
        url = link.split("<")[1].split(">")[0] if 'rel="next"' in link else None
        time.sleep(PAUSE)
    return out


def whole(repo: str, file: str, revision: str, to: Path, streams: int = 8) -> Path:
    """A file of some hundred megabytes, once"""
    if not to.exists():
        far = Remote(repo, file, revision)
        cuts = np.linspace(0, far.size(), streams + 1).astype(int).tolist()
        with ThreadPoolExecutor(streams) as pool:
            parts = list(pool.map(far.read, cuts[:-1], cuts[1:]))
        to.parent.mkdir(parents=True, exist_ok=True)
        new = to.with_suffix(".part")
        with open(new, "wb") as f:
            f.writelines(parts)
        new.rename(to)
    return to


def model(
    repo: str, revision: str, folder: Path, names: list[str], streams: int = 12, within: str = ""
) -> Iterator[tuple[str, torch.Tensor]]:
    """The tensors of a large model, one after the other as they come in, in 16 bits. Each is kept on the disk, so a second start takes
    them from there. within: folder of the model inside the repository, with a slash at its end"""
    folder.mkdir(parents=True, exist_ok=True)
    where = folder / "index.json"
    if not where.exists():
        where.write_bytes(small(repo, within + "model.safetensors.index.json", revision))
    index = json.loads(where.read_text())["weight_map"]
    files, lock = {}, threading.Lock()

    def bring(name: str) -> tuple[str, torch.Tensor]:
        disk = folder / f"{name}.pt16"
        shape = folder / f"{name}.shape"
        if shape.exists():
            return name, torch.from_numpy(np.fromfile(disk, np.int16)).view(torch.bfloat16).reshape(json.loads(shape.read_text()))
        with lock:
            if index[name] not in files:
                files[index[name]] = Tensors(Remote(repo, within + index[name], revision))
        x = files[index[name]][name].contiguous()
        x.view(torch.int16).numpy().tofile(disk)
        shape.write_text(json.dumps(list(x.shape)))
        return name, x

    with ThreadPoolExecutor(streams) as pool:
        waiting = [pool.submit(bring, n) for n in names[: streams + 4]]  # a few ahead, so that the memory stays small
        rest = iter(names[streams + 4 :])
        while waiting:
            yield waiting.pop(0).result()
            if (n := next(rest, None)) is not None:
                waiting.append(pool.submit(bring, n))
