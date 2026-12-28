"""A reader of the public archive of Repair-32B: ranges of bytes, zstd, tar, file by file. Nothing is run or unpickled; only names of other
members are read. A module, used by repair32_parts.py."""

import io
import time
import urllib.error
import urllib.request

import pyarrow as pa

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
URL = "https://huggingface.co/PGCodeLLM/AgenticRL-blackbox-260401_231502_cd7fb81c/resolve/baed682659a37b094d7d0b37e58da652c4664a46/trajectories/260401_231502_cd7fb81c.tar.zst"


class Net(io.RawIOBase):
    """the first `end` bytes of the public file, opened again where it broke off"""

    def __init__(s, end, url=URL):
        s.at, s.end, s.r, s.wait, s.url, s.lost = 0, end, None, 3, url, 0

    def readable(s):
        return True

    def read(s, n=-1):
        if s.at >= s.end:
            return b""
        n = min(1 << 20 if n is None or n < 0 else n, s.end - s.at)
        for _ in range(30):
            try:
                if s.r is None:
                    s.r = urllib.request.urlopen(
                        urllib.request.Request(s.url, headers={"User-Agent": "python-client", "Range": f"bytes={s.at}-{s.end - 1}"}),
                        timeout=60,
                    )
                x = s.r.read(n)
                if x:
                    s.at += len(x)
                    s.wait = 3
                    return x
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    s.wait = max(s.wait, 30)
            except Exception:
                pass
            s.r = None
            s.lost += 1
            time.sleep(s.wait)
            s.wait = min(s.wait * 2, 240)
        raise OSError("gave up")


def files(end):
    """(name, size, mtime, type, content or None) of every member that lies whole in the first `end` bytes"""
    net = Net(end)
    z = pa.CompressedInputStream(pa.PythonFile(net, mode="r"), "zstd")
    buf = bytearray()

    def need(n):
        while len(buf) < n:
            try:
                x = z.read(4 << 20)
            except OSError:
                return False
            if not x:
                return False
            buf.extend(x)
        return True

    long = None
    while need(512):
        h = bytes(buf[:512])
        del buf[:512]
        if not h.strip(b"\0"):
            continue
        raw = h[124:136]
        size = int.from_bytes(raw[1:], "big") if raw[0] & 0x80 else int(raw.rstrip(b"\0 ") or b"0", 8)
        typ = h[156:157]
        pad = -size % 512
        if typ == b"L":
            if not need(size + pad):
                return
            long = bytes(buf[:size]).rstrip(b"\0").decode("utf8", "replace")
            del buf[: size + pad]
            continue
        name = long or (
            (h[345:500].rstrip(b"\0").decode() + "/" if h[345] and h[257:262] == b"ustar" else "")
            + h[:100].rstrip(b"\0").decode("utf8", "replace")
        )
        long = None
        mtime = int(h[136:148].rstrip(b"\0 ") or b"0", 8)
        if not need(size + pad):
            return
        yield name, size, mtime, typ, bytes(buf[:size]) if name.endswith(".txt") else None
        del buf[: size + pad]


if __name__ == "__main__":
    import sys

    t = time.time()
    n = 0
    out = sys.argv[2]
    for name, size, mtime, typ, x in files(int(float(sys.argv[1]) * 1e6)):
        n += 1
        if n <= 12:
            print(name, size, mtime, typ)
        if n in (3,):
            open(out, "wb").write(x)
    print(n, "members", round(time.time() - t, 1), "s")
