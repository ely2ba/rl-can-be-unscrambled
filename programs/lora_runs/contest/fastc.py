"""Python side of fast.c: tokens of a text, and what every response pushes (its own words minus the words that could have stood there).

gcc -O3 -march=native -shared -fPIC -o fast.so fast.c -lm          once, in this folder. A module."""

import ctypes
import os
import sys
import unicodedata
from pathlib import Path

WORK = Path(os.environ.get("WORK", "work"))


from itertools import groupby

import numpy as np
from splitter import Splitter

C = ctypes.CDLL(str(Path(__file__).with_name("fast.so")))
C.split.restype = ctypes.c_int64
ptr = lambda x: x.ctypes.data_as(ctypes.c_void_p)


def table():
    k = np.zeros(0x110000, np.uint8)
    spaces = {9, 11, 12, 32, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000}
    for c in range(0x110000):
        x = unicodedata.category(chr(c))[0]
        k[c] = {"L": 1, "M": 2, "N": 3}.get(x, 0)
    k[list(spaces)] = 4
    k[[10, 13]] = 5
    return k


class Fast:
    def __init__(self):
        import json
        import re

        from splitter import F
        from tokenizers import Tokenizer

        self.t = Tokenizer.from_file(F)
        self.k = table()
        C.classes(ptr(self.k))
        self.sid = {a["content"]: a["id"] for a in json.load(open(F))["added_tokens"]}
        self.special = re.compile("(" + "|".join(re.escape(a) for a in self.sid) + ")")

    def piece(self, text, out):
        s = text.encode(errors="replace")
        n = len(s)
        buf = np.empty(n + 8, np.uint32)
        at, ln = ctypes.c_int64(0), ctypes.c_int64(0)
        while True:
            m = C.split(s, ctypes.c_int64(n), ctypes.byref(at), ctypes.byref(ln), ptr(buf))
            out.append(buf[:m].copy())
            if not ln.value:
                return
            q = s[at.value : at.value + ln.value]
            ids = np.array(self.t.encode(q.decode(), add_special_tokens=False).ids, np.uint32)
            C.add(q, len(q), ptr(ids), len(ids))

    def __call__(self, text):
        out = []
        for part in self.special.split(text) if "<" in text else [text]:
            if part in self.sid:
                out.append(np.array([self.sid[part]], np.uint32))
            elif part:
                self.piece(part if part.isascii() or unicodedata.is_normalized("NFC", part) else unicodedata.normalize("NFC", part), out)
        return np.concatenate(out) if out else np.zeros(0, np.uint32)


def push(x, row, pos, V, rows, tabq, tabw, top=5, lowest=2):
    """-> D [rows, V] (every line's own words with their weights minus the alternatives, the rest on the mean row; sums to 0), mass [rows], (mean own-text 1-p, mean weight)"""
    A, left, mass, st = np.zeros((rows, V)), np.zeros(rows), np.zeros(rows), np.zeros(2)
    x, row, pos = x.astype(np.int32), row.astype(np.int32), pos.astype(np.int32)
    tabq, tabw = np.ascontiguousarray(tabq, np.float64), np.ascontiguousarray(tabw, np.float64)
    assert len(tabw) == len(tabq) + 1
    e = C.grams(
        ptr(x),
        ptr(row),
        ptr(pos),
        ctypes.c_int64(len(x)),
        V,
        top,
        lowest,
        rows,
        ptr(tabq),
        ptr(tabw),
        len(tabq),
        ptr(A),
        ptr(left),
        ptr(mass),
        ptr(st),
    )
    assert e == 0, e
    return A - A.sum(1)[:, None] * (np.bincount(x, minlength=V) / len(x)), mass, st, left
