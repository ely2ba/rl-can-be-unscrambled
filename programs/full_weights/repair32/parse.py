"""One response file of the archive -> numbers. A module, used by walk.py.

The files are texts with one line for every token, first those of the prompt, then those of the response:
    '  [P 1903] id=    24 |...|'      and      '  [R14414] mask=1 logp=  -0.0000542 id=151645 |...|'
No loop over lines: numpy on the raw bytes. A line-by-line reading of 40 files gave the same numbers."""

import numpy as np

V = 151936
DIG = np.zeros(256, np.int64)
DIG[48:58] = np.arange(10)
BAR = b"=" * 80 + b"\n"
P0, R0 = b"RAW TOKEN IDS (prompt only):\n" + BAR, b"RAW TOKEN IDS + ROLLOUT LOGPROBS (response only):\n" + BAR
TEN = 10 ** np.arange(5, -1, -1, dtype=np.int64)
FRA = np.array([1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7])


class Bad(Exception):
    pass


def lines(b, a, e):
    """starts of the lines in b[a:e] (every one ends with a newline, the last perhaps not)"""
    x = b[a:e]
    n = np.flatnonzero(x == 10)
    s = np.empty(len(n) + 1, np.int64)
    s[0] = a
    s[1:] = n + a + 1
    if s[-1] >= e:
        s = s[:-1]
    return s


def number(b, s, off, k=6):
    c = b[s[:, None] + np.arange(off, off + k)]
    return DIG[c] @ TEN[6 - k :]


def one(raw):
    """raw: bytes of one file -> lines of its head, tokens of the prompt, tokens of the response, mask, log-probabilities"""
    h = raw[:4000].split(BAR, 1)[0].decode("utf8", "replace")
    d = {}
    for line in h.split("\n"):
        k, q, v = line.partition(": ")
        if q:
            d[k] = v
    i = raw.find(P0)
    j = raw.find(R0, i + 1)
    # the text of the response may hold these marks itself; take the last pair
    jj = raw.rfind(R0)
    ii = raw.rfind(P0, 0, jj)
    odd = (i != ii) or (j != jj)
    if jj < 0 or ii < 0:
        raise Bad("sections")
    b = np.frombuffer(raw, np.uint8)
    pe = raw.rfind(b"\n\n" + BAR, ii + len(P0), jj)
    s = lines(b, ii + len(P0), pe + 1) if pe > 0 else np.zeros(0, np.int64)
    if len(s) and not ((b[s + 3] == 80).all() and (b[s + 2] == 91).all() and (b[s + 9] == 93).all() and (b[s + 11] == 105).all()):
        raise Bad("prompt lines")
    ask = number(b, s, 14) if len(s) else np.zeros(0, np.int64)
    s = lines(b, jj + len(R0), len(raw))
    while len(s) and b[s[-1]] != 32:
        s = s[:-1]  # an empty last line
    if not (
        (b[s + 3] == 82).all()
        and (b[s + 2] == 91).all()
        and (b[s + 9] == 93).all()
        and (b[s + 11] == 109).all()
        and (b[s + 27] == 46).all()
        and (b[s + 36] == 105).all()
    ):
        raise Bad("response lines")
    say = number(b, s, 39)
    mask = b[s + 16] == 49
    c = b[s[:, None] + np.arange(23, 35)]
    logp = DIG[c[:, :4]] @ np.array([1000.0, 100.0, 10.0, 1.0]) + DIG[c[:, 5:]] @ FRA
    neg = (c[:, :4] == 45).any(1)
    logp = np.where(neg, -logp, logp)
    where = number(b, s, 4, 5)
    if not (where == np.arange(len(s))).all():
        raise Bad("numbering")
    d["odd"] = odd
    return d, ask, say, mask, logp
