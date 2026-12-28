"""A public file read through byte ranges as if it lay on the disk (for columns of parquet files). A module. Nothing is executed."""

import io
import time
import urllib.error
import urllib.request

import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)


def ask(u, h=None):
    w = 3
    for _ in range(20):
        try:
            return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python-client", **(h or {})}), timeout=80)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                raise
            if e.code == 429:
                time.sleep(min(int(e.headers.get("Retry-After") or 30), 300) + 1)  # wait as long as the server asks
                w = 2
                continue
        except OSError:
            pass
        time.sleep(w)
        w = min(2 * w, 240)
    raise OSError("gave up")


class Far(io.RawIOBase):
    """a file of which every piece is fetched when it is read"""

    def __init__(s, u):
        s.u, s.p, s.got = u, 0, 0
        s.n = int(ask(u, {"Range": "bytes=0-0"}).headers["Content-Range"].split("/")[1])

    def seekable(s):
        return True

    def readable(s):
        return True

    def tell(s):
        return s.p

    def seek(s, o, w=0):
        s.p = {0: o, 1: s.p + o, 2: s.n + o}[w]
        return s.p

    def read(s, k=-1):
        k = s.n - s.p if k is None or k < 0 else min(k, s.n - s.p)
        if k <= 0:
            return b""
        x = b""
        for _ in range(8):
            try:
                x = ask(s.u, {"Range": f"bytes={s.p}-{s.p + k - 1}"}).read()
            except OSError:
                x = b""
            if len(x) == k:
                break
        if len(x) != k:
            raise OSError("short read")
        s.p += k
        s.got += k
        return x


class Two(io.RawIOBase):
    """a parquet file of which only the end and the first columns are fetched: two requests"""

    def __init__(s, u, columns):
        r = ask(u, {"Range": "bytes=-131072"})
        s.n = int(r.headers["Content-Range"].split("/")[1])
        s.end, s.head, s.p, stop = r.read(), b"", 0, 0
        m = pq.ParquetFile(s).metadata
        for g in range(m.num_row_groups):
            for c in range(m.num_columns):
                x = m.row_group(g).column(c)
                if x.path_in_schema.split(".")[0] in columns:
                    stop = max(stop, max(x.data_page_offset, x.dictionary_page_offset or 0) + x.total_compressed_size)
        s.p = 0
        for _ in range(6):
            try:
                s.head = ask(u, {"Range": f"bytes=0-{stop - 1}"}).read()
            except OSError:
                continue
            if len(s.head) == stop:
                break
        if len(s.head) != stop:
            raise OSError("short read")

    def seekable(s):
        return True

    def readable(s):
        return True

    def tell(s):
        return s.p

    def seek(s, o, w=0):
        s.p = {0: o, 1: s.p + o, 2: s.n + o}[w]
        return s.p

    def read(s, k=-1):
        k = s.n - s.p if k is None or k < 0 else min(k, s.n - s.p)
        a = s.n - len(s.end)
        x = s.end[s.p - a : s.p - a + k] if s.p >= a else s.head[s.p : s.p + k]
        if len(x) != k:
            raise OSError(f"not fetched: {s.p} {k}")
        s.p += k
        return x
