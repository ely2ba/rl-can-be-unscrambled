"""A byte range of a public file as one unbroken stream: long range requests, reads on where a lost connection stopped, growing pauses.

A module, used by tables.py, axis.py and heads.py (one matrix of a checkpoint, 1.6 GB) and by walk.py and truth.py (the archive of the
run, 45 GB). Nothing is executed."""

import time
import urllib.error
import urllib.request

from common import RUN, START, D, V
from net2 import Table, address

ARCHIVE, SIZE = "trajectories/260401_231502_cd7fb81c.tar.zst", 45414781980


class Flow:
    def __init__(s, url, a, b, piece=256 << 20):
        s.u, s.at, s.end, s.piece, s.r, s.stop, s.wait, s.lost, s.asked = url, a, b, piece, None, a, 2.0, 0, 0

    def _open(s):
        s.stop = min(s.end, s.at + s.piece)
        q = urllib.request.Request(s.u, headers={"User-Agent": "python-client", "Range": f"bytes={s.at}-{s.stop - 1}"})
        s.r = urllib.request.urlopen(q, timeout=60)
        s.asked += 1
        if s.r.status != 206:
            raise OSError(f"status {s.r.status}")

    def read(s, n):
        """up to n bytes, b'' only at the end"""
        tries = 0
        while s.at < s.end:
            try:
                if s.r is None:
                    s._open()
                x = s.r.read(min(n, s.stop - s.at))
                if x:
                    s.at += len(x)
                    s.wait = 2.0
                    if s.at >= s.stop:
                        s.r.close()
                        s.r = None
                    return x
                s.r = None
                raise OSError("short")
            except urllib.error.HTTPError as e:
                s.r = None
                if e.code in (401, 403, 404, 416) and tries > 3:
                    raise
                if e.code == 429:
                    s.wait = max(s.wait, 20)
            except Exception:  # reset, timeout, incomplete read
                s.r = None
            s.lost += 1
            tries += 1
            if tries > 40:
                raise OSError("gave up")
            time.sleep(s.wait)
            s.wait = min(s.wait * 2, 300)
        return b""

    def exactly(s, n):
        out = bytearray()
        while len(out) < n:
            x = s.read(min(4 << 20, n - len(out)))
            if not x:
                break
            out += x
        return bytes(out)


def matrix(step, name):
    """one matrix of the checkpoint after a step (0: the start model), row after row"""
    t = Table(RUN, name, f"global_step_{step}") if step else Table(START, name)
    assert t.shape == [V, D]
    return Flow(t.url, t.start, t.start + V * D * 2, piece=512 << 20)


class Raw:
    """a Flow in the form that pyarrow wants"""

    closed = False

    def __init__(s, flow):
        s.flow = flow

    def read(s, k=-1):
        return s.flow.read(k if k and k > 0 else 1 << 20)

    def readable(s):
        return True

    def seekable(s):
        return False

    def writable(s):
        return False

    def close(s):
        s.closed = True


def archive(copy=None):
    """the archive of the run, unpacked, as a stream (texts of the responses and the trainer's batch files); copy: a copy on the disk"""
    import pyarrow as pa

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    flow = None if copy else Flow(address(RUN, ARCHIVE), 0, SIZE)
    return flow, pa.CompressedInputStream(pa.memory_map(copy) if copy else pa.PythonFile(Raw(flow), mode="r"), "zstd")
