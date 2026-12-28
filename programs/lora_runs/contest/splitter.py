"""The word splitting (tokenizer) of the Qwen models, several times faster than the library: the same cut into pieces with Python's re,
every piece looked up in a dictionary, new pieces given to the library once. A module."""

import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

WORK = Path(os.environ.get("WORK", "work"))

os.environ.setdefault("RAYON_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from itertools import chain, groupby

import numpy as np

F = f"{WORK}/contest/dl/qwen/Qwen3.8-27B.tokenizer.json"


def cls(kind):
    """all characters of a Unicode kind (L letters, N numbers) as ranges for re"""
    out, a = [], None
    for c in range(0x110000 + 1):
        yes = c < 0x110000 and unicodedata.category(chr(c))[0] == kind
        if yes and a is None:
            a = c
        if not yes and a is not None:
            out.append((a, c - 1))
            a = None
    return "".join(f"\\U{x:08x}" if x == y else f"\\U{x:08x}-\\U{y:08x}" for x, y in out)


class Splitter(dict):
    def __init__(self):
        from tokenizers import Tokenizer

        self.t = Tokenizer.from_file(F)
        L, N, K = cls("L"), cls("N"), cls("M")
        head = "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
        self.pat = re.compile(rf"{head}|[^\r\n{L}{N}]?[{L}{K}]+|[{N}]| ?[^\s{L}{K}{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+").findall
        self.asc = re.compile(rf"{head}|[^\r\nA-Za-z0-9]?[A-Za-z]+|[0-9]| ?[^\sA-Za-z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+").findall
        self.cut = re.compile(r"(?<=\n)(?=\S)").split  # a safe place: after a line's end, before something that is no space
        self.special = re.compile("(" + "|".join(re.escape(a["content"]) for a in json.load(open(F))["added_tokens"]) + ")")
        self.sid = {a["content"]: a["id"] for a in json.load(open(F))["added_tokens"]}

    def __missing__(self, piece):
        v = self[piece] = tuple(self.t.encode(piece, add_special_tokens=False).ids)
        return v

    def __call__(self, text):
        out = []
        for part in self.special.split(text):
            if not part:
                continue
            if part in self.sid:
                out.append((self.sid[part],))
                continue
            if part.isascii():
                out += [self[p] for p in self.asc(part)]
                continue
            for plain, lines in groupby(self.cut(part), str.isascii):
                q = "".join(lines)
                out += [self[p] for p in (self.asc(q) if plain else self.pat(unicodedata.normalize("NFC", q)))]
        return np.fromiter(chain.from_iterable(out), np.uint32)
