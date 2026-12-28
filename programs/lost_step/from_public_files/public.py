"""The public files that the programs of this folder read: names, revisions, one checkpoint, one step of a log.

A module. The downloads go through programs/full_weights/net2.py (parts of files by byte range, growing pauses, nothing is executed)."""

import io
import os
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parents[1] / "full_weights"))
from net2 import PINS, Table, address, get  # noqa: E402

WORK = Path(os.environ.get("WORK", "work"))
V, D = 151936, 2048  # rows of the input embedding, numbers in a row (30B)
START, NAME = "Qwen/Qwen3-30B-A3B-Instruct-2507", "model.embed_tokens.weight"
LOGS = {
    "first": "datasets/ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts",
    "second": "datasets/ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts-r2e_moe_maxrl_09111923",
}
IMITATION = "max-rl/sft_last200_qwen3_30b_a3b_r2e_checkpoints"
PINS.setdefault(IMITATION, "d8d4cbf496719813789849a7b4184d3eb6bdd616")
TASKS = "datasets/R2E-Gym/R2E-Gym-Subset"  # the public tasks of the runs: which repository does a task belong to?
PINS.setdefault(TASKS, "2e8108ff942f24fcb5686badfaf7f9a8808566d5")
CHECKPOINTS = {"first": range(0, 201, 10), "second": range(0, 131, 10), "imitation": [*range(0, 181, 20), 199]}


def embedding(run, step):
    """the input embedding of a checkpoint (0: the start model); .rows(i, j) -> 16-bit numbers as uint16"""
    if step == 0:
        return Table(START, NAME)
    if run == "imitation":
        return Table(IMITATION, NAME, f"global_step_{step}")
    return Table(f"ftajwar/step_{step}_uniagent" + ("_ours" if run == "second" else ""), NAME)


class Pieces(io.RawIOBase):
    """a file of which only some byte ranges are here"""

    def __init__(self, size, parts):
        super().__init__()
        self.size, self.parts, self.at = size, parts, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, k, how=0):
        self.at = k if how == 0 else self.at + k if how == 1 else self.size + k
        return self.at

    def read(self, k=-1):
        k = self.size - self.at if k is None or k < 0 else min(k, self.size - self.at)
        for a, x in self.parts:
            if a <= self.at and self.at + k <= a + len(x):
                y = x[self.at - a : self.at - a + k]
                self.at += k
                return y
        raise OSError(f"bytes {self.at} to {self.at + k} are not here")


def columns(url, names, size):
    """some columns of a public parquet file as a table; the rest is not fetched"""
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(1)
    tail = get(url, max(0, size - 70000), size)
    length = struct.unpack("<I", tail[-8:-4])[0]
    if length + 8 > len(tail):
        tail = get(url, size - length - 8, size)
    meta, spans = pq.read_metadata(io.BytesIO(b"PAR1" + tail[-(length + 8) :])), []
    for g in range(meta.num_row_groups):
        for i in range(meta.row_group(g).num_columns):
            c = meta.row_group(g).column(i)
            if c.path_in_schema.split(".")[0] in names:
                a = min(x for x in (c.dictionary_page_offset, c.data_page_offset) if x is not None)
                spans.append([a, a + c.total_compressed_size])
    spans.sort()
    lots = [spans[0]]
    for a, b in spans[1:]:
        if a - lots[-1][1] < 200000:
            lots[-1][1] = max(b, lots[-1][1])
        else:
            lots.append([a, b])
    parts = [(a, get(url, a, b)) for a, b in lots] + [(size - len(tail), tail)]
    return pq.ParquetFile(pa.PythonFile(Pieces(size, parts), mode="r")).read(columns=list(names), use_threads=False)


def size_of(url):
    """length of a public file"""
    import urllib.request

    ask = urllib.request.Request(url, headers={"User-Agent": "python-client", "Range": "bytes=0-7"})
    with urllib.request.urlopen(ask, timeout=90) as r:
        return int(r.headers["Content-Range"].split("/")[1])


def step_of_log(run, step, names):
    """columns of the log of one step (one row per response)"""
    url = address(LOGS[run], f"data/step_{step:05d}.parquet")
    return columns(url, names, size_of(url))


def flat(t, name):
    """a column of lists -> all numbers in one array, where each list begins"""
    x = t[name].combine_chunks()
    return x.values.to_numpy(zero_copy_only=False), x.offsets.to_numpy()


def trained(run, success, group, own):
    """which responses were trained on: in the first run all of prompts with 1 to 7 successes, in the second the successes of
    prompts with fewer than six of eight; own: number of generated tokens with loss"""
    many, right = np.bincount(group)[group], np.bincount(group, success)[group]
    if run == "first":
        return (own > 0) & (right > 0) & (right < many)
    return (own > 0) & success & (right / many < 0.75)


def steps(run, words):
    """'3 7-9' as numbers, without the lost step 50 of the first run"""
    out = []
    for x in words:
        a, *b = x.split("-")
        out += range(int(a), int(b[0] if b else a) + 1)
    return [s for s in out if (run, s) != ("first", 50)]
