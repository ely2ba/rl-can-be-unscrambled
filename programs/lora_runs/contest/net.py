"""Ranges of bytes over one kept-open connection, neutral name, growing pauses, status 429 respected. A module."""

import http.client
import json
import os
import ssl
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

HUB = "https://huggingface.co/"
UA = {"User-Agent": "python-client"}
_c, _signed = {}, {}
_list = json.loads((Path(__file__).resolve().parents[3] / "runs" / "runs.json").read_text())
PINS = {x["repository"]: x["revision"] for part in ("runs", "start_models", "other_files") for x in _list[part]}


def revision(repo):
    """the commit of a repository that we read, from runs/runs.json"""
    return PINS[repo]


def _conn(host):
    if host not in _c:
        proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
        at = urllib.parse.urlparse(proxy) if proxy else None
        c = http.client.HTTPSConnection(*((at.hostname, at.port) if at else (host, 443)), timeout=90, context=ssl.create_default_context())
        if at:
            c.set_tunnel(host, 443)
        _c[host] = c
    return _c[host]


def drop(host):
    try:
        _c.pop(host).close()
    except Exception:
        pass


def raw(url, headers):
    u = urllib.parse.urlparse(url)
    c = _conn(u.netloc)
    c.request("GET", u.path + ("?" + u.query if u.query else ""), headers=UA | headers)
    r = c.getresponse()
    return r.status, r.headers, r.read()


def signed(url, fresh=False):
    """address behind the hub's redirect (kept for some minutes)"""
    if fresh or url not in _signed or time.time() - _signed[url][1] > 1500:
        at = url
        for hop in range(5):
            st, h, b = raw(at, {"Range": "bytes=0-0"})
            if st in (301, 302, 303, 307, 308):
                at = urllib.parse.urljoin(at, h["Location"])
                continue
            if st in (200, 206):
                break
            raise urllib.error.HTTPError(at.split("?")[0], st, "hub", h, None)
        _signed[url] = (at, time.time())
    return _signed[url][0]


def get(url, a=None, b=None, tries=9):
    pause = 3
    for k in range(tries):
        host = None
        try:
            at = signed(url, fresh=k > 1)
            host = urllib.parse.urlparse(at).netloc
            st, h, x = raw(at, {"Range": f"bytes={a}-{b - 1}"} if b is not None else {})
            if st in (200, 206) and (b is None or len(x) == b - a):
                return x
            if st == 429:
                time.sleep(4 * pause)
            raise OSError(f"status {st}, {len(x)} bytes")
        except urllib.error.HTTPError as e:
            if e.code in (401, 404, 416):
                raise
            print("hub", e.code, "wait", pause * (4 if e.code == 429 else 1), flush=True)
            time.sleep(pause * (4 if e.code == 429 else 1))
        except (OSError, http.client.HTTPException, KeyError) as e:
            print("net", type(e).__name__, str(e)[:80], "wait", pause, flush=True)
            time.sleep(pause)
        for h in list(_c):
            drop(h)  # after any error start with fresh connections
        pause = min(pause * 1.8, 120)
    raise OSError("gave up on " + url[:100])


class File:
    """one safetensors file: header once, then single tensors as raw bf16 bits (uint16)"""

    def __init__(self, repo, file):
        self.url = f"{HUB}{repo}/resolve/{revision(repo)}/{file}"
        x = get(self.url, 0, 8 + 200000)
        n = struct.unpack("<Q", x[:8])[0]
        x = x if len(x) >= 8 + n else get(self.url, 0, 8 + n)
        self.head, self.start = json.loads(x[8 : 8 + n]), 8 + n

    def bits(self, name):
        e = self.head[name]
        a, b = e["data_offsets"]
        assert e["dtype"] == "BF16", e
        return np.frombuffer(get(self.url, self.start + a, self.start + b), "<u2").reshape(e["shape"])

    def rows(self, name, a, b):
        e = self.head[name]
        w = e["shape"][1] * 2
        assert e["dtype"] == "BF16"
        o = self.start + e["data_offsets"][0]
        return np.frombuffer(get(self.url, o + a * w, o + b * w), "<u2").reshape(b - a, -1)


def f32(x):
    return (x.astype(np.uint32) << 16).view(np.float32)
