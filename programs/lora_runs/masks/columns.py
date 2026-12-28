"""Single columns out of large public parquet files, over range requests. A module."""

import io
import struct
import sys
import urllib.request
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # hub.py
from hub import HUB, get

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
pa.set_memory_pool(pa.system_memory_pool())


def size(u, tries=6):
    import time

    for i in range(tries):
        try:
            r = urllib.request.Request(u, headers={"User-Agent": "python-client", "Range": "bytes=0-0"})
            with urllib.request.urlopen(r, timeout=60) as x:
                return int(x.headers["Content-Range"].split("/")[1])
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404, 416):
                raise
        except OSError:
            pass
        time.sleep(3 * 2**i)
    raise OSError("no size: " + u[:100])


class Far:
    """columns of all row groups (or one), each column chunk fetched in one request"""

    def __init__(s, u, n=None):
        s.u, s.n = u, n or size(u)
        b = get(u, max(0, s.n - 65536), s.n)
        L = struct.unpack("<I", b[-8:-4])[0]
        if L + 8 > len(b):
            b = get(u, s.n - L - 8, s.n)
        s.tail = b
        s.meta = pq.read_metadata(io.BytesIO(b"PAR1" + b[-(L + 8) :]))

    def read(s, columns, groups=None):
        """a table; the bytes that were not fetched stand as zeros in a sparse buffer that is never touched"""
        groups = range(s.meta.num_row_groups) if groups is None else groups
        have = []
        for g in groups:
            rg = s.meta.row_group(g)
            for i in range(rg.num_columns):
                c = rg.column(i)
                if c.path_in_schema.split(".")[0] in columns:
                    a = c.dictionary_page_offset if c.dictionary_page_offset is not None else c.data_page_offset
                    a = min(a, c.data_page_offset)
                    have.append((a, a + c.total_compressed_size))
        have.sort()
        lots = []
        for a, b in have:
            if lots and a - lots[-1][1] < 65536:
                lots[-1][1] = max(b, lots[-1][1])
            else:
                lots.append([a, b])
        parts = {a: get(s.u, a, b) for a, b in lots}
        f = Sparse(s.n, parts, s.tail)
        return pq.ParquetFile(pa.PythonFile(f, mode="r")).read_row_groups(list(groups), columns=list(columns), use_threads=False)


class Sparse:
    def __init__(s, n, parts, tail):
        s.n, s.p, s.at, s.closed = n, sorted([(a, a + len(b), b) for a, b in parts.items()] + [(n - len(tail), n, tail)]), 0, False

    def seek(s, k, how=0):
        s.at = k if how == 0 else s.at + k if how == 1 else s.n + k
        return s.at

    def tell(s):
        return s.at

    def size(s):
        return s.n

    def read(s, k=-1):
        k = s.n - s.at if k is None or k < 0 else min(k, s.n - s.at)
        for a, b, x in s.p:
            if a <= s.at and s.at + k <= b:
                y = x[s.at - a : s.at - a + k]
                s.at += k
                return y
        raise OSError(f"bytes {s.at} to {s.at + k} were not fetched")

    def readable(s):
        return True

    def seekable(s):
        return True

    def writable(s):
        return False

    def flush(s):
        pass

    def close(s):
        s.closed = True
