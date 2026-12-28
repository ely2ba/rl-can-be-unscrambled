"""Repair-32B: takes the drawn responses out of the public archive of the run and stores them as numbers.

    WORK=work python texts_32b.py

Reads experiments/one_pass/repair_32b/home/key.json (the responses that were drawn by lot before any pass) and the public archive, 45 GB
of zstd around a tar file, once and as a stream: one text file per response with token ids, loss mask and the sampler's log-probabilities.
Every other member is thrown away unread. About 25 minutes with a fast line; it stops when all are found. Nothing is unpickled.
Writes WORK/repair32/key.json (a copy) and texts/a.npz (120 responses of steps 170 to 177), texts/b.npz (80 of steps 20 to 29): number
(running number of the response in the archive), ask, ask_n (prompt), say, say_n (response with tool output), mask (token has loss), known.
These files hold token ids of public responses. They are for the pass only."""

import json
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from queue import Queue

import numpy as np
import zstandard

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fetch import Remote  # noqa: E402

OUT = Path(os.environ.get("WORK", "work")) / "repair32"
KEY = Path(__file__).resolve().parents[3] / "experiments/one_pass/repair_32b/home/key.json"
REPO, REVISION = "PGCodeLLM/AgenticRL-blackbox-260401_231502_cd7fb81c", "baed682659a37b094d7d0b37e58da652c4664a46"
FILE = "trajectories/260401_231502_cd7fb81c.tar.zst"
PIECE, STREAMS = 32 * 2**20, 8


class Far:
    """the bytes of the archive in their order, fetched a few pieces ahead"""

    def __init__(self, far: Remote) -> None:
        self.far, self.size, self.at, self.buf = far, far.size(), 0, memoryview(b"")
        self.ready = [Queue(2) for _ in range(STREAMS)]
        for k in range(STREAMS):
            threading.Thread(target=self.bring, args=(k,), daemon=True).start()
        self.n = 0

    def bring(self, k: int) -> None:
        for a in range(k * PIECE, self.size, STREAMS * PIECE):
            self.ready[k].put(self.far.read(a, min(a + PIECE, self.size)))

    def read(self, n: int = -1) -> bytes:
        if not len(self.buf):
            if self.n * PIECE >= self.size:
                return b""
            self.buf, self.n = memoryview(self.ready[self.n % STREAMS].get()), self.n + 1
        x, self.buf = self.buf[:n] if n > 0 else self.buf, self.buf[n:] if n > 0 else memoryview(b"")
        self.at += len(x)
        return bytes(x)


class Members:
    """(name, content or None) of the files of a tar stream; content only if `wanted(name)`"""

    def __init__(self, source: object, wanted: Callable[[str], bool]) -> None:
        self.z = zstandard.ZstdDecompressor().stream_reader(source, read_size=2**20)
        self.wanted, self.buf, self.total = wanted, b"", 0

    def take(self, n: int, keep: bool = True) -> bytes | None:
        parts, left = [], n
        while left:
            x = self.buf if self.buf else self.z.read(2**22)
            if not x:
                raise EOFError
            part, self.buf = x[:left], x[left:]
            left -= len(part)
            if keep:
                parts.append(part)
        self.total += n
        return b"".join(parts) if keep else None

    def __iter__(self) -> Iterator[tuple[str, bytes | None]]:
        long = None
        octal = lambda b: int.from_bytes(b[1:], "big") if b[0] & 0x80 else int(b.split(b"\0")[0].strip() or b"0", 8)
        while True:
            try:
                h = self.take(512)
                if h == b"\0" * 512:
                    continue
                size, kind = octal(h[124:136]), h[156:157]
                pad = (size + 511) // 512 * 512
                if kind == b"L":
                    long = self.take(pad)[:size].rstrip(b"\0").decode("utf8", "replace")
                    continue
                name, long = long or h[:100].split(b"\0")[0].decode("utf8", "replace"), None
                keep = kind in (b"0", b"\0") and self.wanted(name)
                x = self.take(pad, keep)
                yield name, x[:size] if keep else None
            except EOFError:
                return


def number(name: str) -> int:
    """the running number of a response, -1 for all other files"""
    x = re.search(r"-swe-.+-[0-9a-f]{8}-\d{12}-R(\d+)\.txt$", name)
    return int(x[1]) if x else -1


# ---------------------------------------------------------------- one text file -> numbers, without a loop over its lines
# '  [P 1903] id=    24 |...|'      and      '  [R14414] mask=1 logp=  -0.0000542 id=151645 |...|'

DIGIT = np.zeros(256, np.int64)
DIGIT[48:58] = np.arange(10)
BAR = b"=" * 80 + b"\n"
PROMPT, RESPONSE = b"RAW TOKEN IDS (prompt only):\n" + BAR, b"RAW TOKEN IDS + ROLLOUT LOGPROBS (response only):\n" + BAR


def starts(b: np.ndarray, a: int, e: int) -> np.ndarray:
    """starts of the lines in b[a:e] (every one ends with a newline, the last perhaps not)"""
    s = np.append(a, np.flatnonzero(b[a:e] == 10) + a + 1)
    return s[:-1] if s[-1] >= e else s


def whole(b: np.ndarray, s: np.ndarray, first: int, wide: int = 6) -> np.ndarray:
    """the whole number that stands at the same place of every line"""
    return DIGIT[b[s[:, None] + np.arange(first, first + wide)]] @ 10 ** np.arange(wide - 1, -1, -1, dtype=np.int64)


def letters(b: np.ndarray, s: np.ndarray, **at: str) -> None:
    """every line must have these letters at these places"""
    for place, letter in at.items():
        if not (b[s + int(place[1:])] == ord(letter)).all():
            raise ValueError("a line does not look as expected")


def one(raw: bytes) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """-> what the head says, prompt, response, mask, log-probabilities"""
    head = dict(line.split(": ", 1) for line in raw[:4000].split(BAR, 1)[0].decode("utf8", "replace").split("\n") if ": " in line)
    # the text of a response may hold these marks itself: the last pair counts
    say_at = raw.rfind(RESPONSE)
    ask_at = raw.rfind(PROMPT, 0, say_at)
    if say_at < 0 or ask_at < 0:
        raise ValueError("a section is missing")
    b, end = np.frombuffer(raw, np.uint8), raw.rfind(b"\n\n" + BAR, ask_at + len(PROMPT), say_at)
    s = starts(b, ask_at + len(PROMPT), end + 1) if end > 0 else np.zeros(0, np.int64)
    letters(b, s, _2="[", _3="P", _9="]", _11="i")
    ask = whole(b, s, 14)
    s = starts(b, say_at + len(RESPONSE), len(raw))
    while len(s) and b[s[-1]] != 32:  # an empty last line
        s = s[:-1]
    letters(b, s, _2="[", _3="R", _9="]", _11="m", _27=".", _36="i")
    if not (whole(b, s, 4, 5) == np.arange(len(s))).all():
        raise ValueError("the tokens are not numbered in order")
    c = b[s[:, None] + np.arange(23, 35)]
    logp = DIGIT[c[:, :4]] @ np.array([1000.0, 100.0, 10.0, 1.0]) + DIGIT[c[:, 5:]] @ 10.0 ** -np.arange(1, 8)
    return head, ask, whole(b, s, 39), b[s + 16] == 49, np.where((c[:, :4] == 45).any(1), -logp, logp)


# ----------------------------------------------------------------


def store(part: str, who: list[int], found: dict) -> None:
    cat = lambda k, kind: np.concatenate([found[n][k].astype(kind) for n in who])
    size = lambda k: np.array([len(found[n][k]) for n in who])
    out = dict(ask=cat(0, np.int32), ask_n=size(0), say=cat(1, np.int32), say_n=size(1), mask=cat(2, bool), known=cat(3, np.float32))
    np.savez_compressed(OUT / "texts/half.npz", number=np.array(who), **out)
    (OUT / "texts/half.npz").rename(OUT / f"texts/{part}.npz")
    print(time.strftime("%H:%M:%S"), f"part {part} is complete: {len(who)} responses", flush=True)


def main(source: object = None) -> None:
    (OUT / "texts").mkdir(parents=True, exist_ok=True)
    (OUT / "key.json").write_bytes(KEY.read_bytes())
    drawn = json.loads(KEY.read_text())
    parts = {p: sorted(x["number"] for x in drawn if x["group"] == name) for p, name in (("a", "near"), ("b", "old"))}
    parts = {p: who for p, who in parts.items() if not (OUT / f"texts/{p}.npz").exists()}
    want, found, begin, said = {n for who in parts.values() for n in who}, {}, time.time(), 0.0
    if not want:
        return
    source = source or Far(Remote(REPO, FILE, REVISION))
    tar = Members(source, lambda name: number(name) in want and number(name) not in found)
    for name, raw in tar:
        if raw is not None:
            head, *text = one(raw)
            if [len(text[0]), len(text[1]), text[2].sum()] != [int(head[f"{k} tokens"]) for k in ("Prompt", "Response", "Trainable")]:
                raise ValueError(f"the counts of {name} do not agree")
            found[number(name)] = text
            for p in [p for p, who in parts.items() if set(who) <= set(found)]:
                store(p, parts.pop(p), found)
            if not parts:
                break
        if time.time() - said > 30:
            said = time.time()
            print(time.strftime("%H:%M:%S"), f"{len(found)} of {len(want)} found, unpacked {tar.total / 1e9:.1f} GB", flush=True)
    print("incomplete" if parts else "done", f"{len(found)} responses, {time.time() - begin:.0f} s", flush=True)


if __name__ == "__main__":
    main()
