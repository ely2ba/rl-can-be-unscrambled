"""Public files over ordinary HTTPS: whole small files, byte ranges of large ones, one matrix of a checkpoint. A module.
No login, no company name in the User-Agent, growing pauses. Nothing is executed, nothing is unpickled."""

import http.client
import json
import os
import ssl
import struct
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

HUB, AGENT = "https://huggingface.co/", {"User-Agent": "python-client"}


def get(url, part=None, tries=8, final=False):
    """the whole file, or the bytes part[0] up to (not including) part[1]; final: also the address that it was sent from"""
    pause = 3
    for _ in range(tries):
        try:
            head = AGENT | ({"Range": f"bytes={part[0]}-{part[1] - 1}"} if part else {})
            with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=90) as r:
                b, sent_from = r.read(), r.geturl()
            if part and len(b) != part[1] - part[0]:
                raise OSError(f"{len(b)} bytes instead of {part[1] - part[0]}")
            return (b, sent_from) if final else b
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 404, 416):
                raise
            pause *= 2 if e.code == 429 else 1
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(pause)
        pause = min(pause * 2, 120)
    raise OSError("gave up on " + url[:120])


class Line:
    """one connection that stays open, for many small byte ranges"""

    def __init__(self):
        self.connection = self.host = None

    def open(self, host):
        context, proxy = ssl.create_default_context(), urllib.parse.urlparse(os.environ.get("HTTPS_PROXY") or "")
        if proxy.hostname:
            self.connection = http.client.HTTPSConnection(proxy.hostname, proxy.port, timeout=90, context=context)
            self.connection.set_tunnel(host, 443)
        else:
            self.connection = http.client.HTTPSConnection(host, timeout=90, context=context)
        self.host = host

    def part(self, url, first, end, tries=6):
        u, pause = urllib.parse.urlparse(url), 2
        for go in range(tries):
            try:
                if self.connection is None or self.host != u.netloc:
                    self.open(u.netloc)
                path = u.path + ("?" + u.query if u.query else "")
                self.connection.request("GET", path, headers=AGENT | {"Range": f"bytes={first}-{end - 1}"})
                r = self.connection.getresponse()
                b = r.read()
                if r.status == 206 and len(b) == end - first:
                    return b
                raise OSError(f"status {r.status}, {len(b)} bytes")
            except (OSError, http.client.HTTPException):
                self.connection = None
                if go == tries - 1:
                    raise
                time.sleep(pause)
                pause *= 2


class Tensors:
    """single matrices of one safetensors file"""

    def __init__(self, repo, file, revision, line=None):
        self.line = line or Line()
        first, self.url = get(f"{HUB}{repo}/resolve/{revision}/{file}", (0, 8), final=True)
        n = struct.unpack("<Q", first)[0]
        self.head, self.start = json.loads(self.line.part(self.url, 8, 8 + n)), 8 + n

    def raw(self, name):
        x = self.head[name]
        a, b = x["data_offsets"]
        return self.line.part(self.url, self.start + a, self.start + b), x["dtype"], x["shape"]

    def bits(self, name):
        """a matrix of 16-bit numbers as they lie in the file"""
        b, kind, shape = self.raw(name)
        assert kind == "BF16", kind
        return np.frombuffer(b, "<u2").reshape(shape)


class Flow:
    """a byte range of a public file as one unbroken stream: it reads on where a lost connection stopped"""

    def __init__(self, url, first, end, piece=512 << 20):
        self.url, self.at, self.end, self.piece, self.answer, self.stop = url, first, end, piece, None, first

    def read(self, n):
        pause = 2
        for _ in range(40):
            if self.at >= self.end:
                return b""
            try:
                if self.answer is None:
                    self.stop = min(self.end, self.at + self.piece)
                    head = AGENT | {"Range": f"bytes={self.at}-{self.stop - 1}"}
                    self.answer = urllib.request.urlopen(urllib.request.Request(self.url, headers=head), timeout=60)
                    if self.answer.status != 206:
                        raise OSError(f"status {self.answer.status}")
                x = self.answer.read(min(n, self.stop - self.at))
                if x:
                    self.at += len(x)
                    if self.at >= self.stop:
                        self.answer = None
                    return x
            except (OSError, http.client.HTTPException):
                pass
            self.answer = None
            time.sleep(pause)
            pause = min(pause * 2, 300)
        raise OSError("gave up on " + self.url[:120])

    def exactly(self, n):
        out = bytearray()
        while len(out) < n:
            x = self.read(min(4 << 20, n - len(out)))
            assert x, "the file ended too early"
            out += x
        return bytes(out)


def matrix(repo, name, revision, folder=""):
    """where one matrix of a public model lies -> a stream, its shape"""
    base = f"{HUB}{repo}/resolve/{revision}/{folder}"
    file = json.loads(get(base + "model.safetensors.index.json"))["weight_map"][name]
    n = struct.unpack("<Q", get(base + file, (0, 8)))[0]
    h = json.loads(get(base + file, (8, 8 + n)))[name]
    assert h["dtype"] == "BF16", h
    return Flow(base + file, 8 + n + h["data_offsets"][0], 8 + n + h["data_offsets"][1]), h["shape"]


def bf(x):
    """16-bit numbers of the brain format as float32"""
    return (x.astype(np.uint32) << 16).view(np.float32)
