"""A read-only file over HTTP ranges, for pyarrow. A module. Nothing is executed, nothing whole is fetched."""

import io, sys, time, urllib.request, urllib.error


class Ranged(io.RawIOBase):
    def __init__(s, url):
        s.url, s.p, s.got, s.calls = url, 0, 0, 0
        r = s._open({"Range": "bytes=0-0"})
        s.n = int(r.headers["Content-Range"].split("/")[1])
        r.read()

    def _open(s, h):
        wait = 3
        for k in range(8):
            try:
                return urllib.request.urlopen(urllib.request.Request(s.url, headers={"User-Agent": "python-client"} | h), timeout=60)
            except urllib.error.HTTPError as e:
                if e.code in (401, 403, 404, 416):
                    raise
            except OSError:
                pass
            time.sleep(wait)
            wait *= 2
        raise OSError("gave up")

    def readable(s):
        return True

    def seekable(s):
        return True

    def tell(s):
        return s.p

    def seek(s, o, w=0):
        s.p = o if w == 0 else s.p + o if w == 1 else s.n + o
        return s.p

    def size(s):
        return s.n

    def read(s, k=-1):
        k = s.n - s.p if k is None or k < 0 else min(k, s.n - s.p)
        if k <= 0:
            return b""
        for go in range(6):
            x = s._open({"Range": f"bytes={s.p}-{s.p + k - 1}"}).read()
            if len(x) == k:
                break
            time.sleep(3)
        s.p += k
        s.got += k
        s.calls += 1
        return x

    def readinto(s, b):
        x = s.read(len(b))
        b[: len(x)] = x
        return len(x)
