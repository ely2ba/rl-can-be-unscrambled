"""One pass over the public archive of Repair-32B: every response becomes a few numbers, no text is kept.

    WORK=<folder> python walk.py                 reads the archive over the network (45.4 GB, 418 GB unpacked)
    WORK=<folder> python walk.py <file>          reads a copy of the archive on the disk

The trainer's own batch files lie in the same archive. Of them, and of everything else that is not a response, only name, size and
time are written down (others.tsv); the content is thrown away unread.

Writes WORK/repair32/blk/<block>_<part>.npz, 512 running numbers a block. One entry is one response:
    num       running number                     stamp, mtime  when it began (from the name of the file), when its file was written
    task      name of the task                   status        0 completed, 1 cut off
    total, prompt, response, ntrain              tokens in all, of the prompt, of the response, tokens that the log calls trainable
    records, turns, overflow                     calls, pieces of own text, ended because the room was full
    eval_ms, total_ms                            time of the tests, time in all (from the head of the file)
    last      place of the last trainable token  sumlogp, sumpush   sums over the trainable tokens
    tail, tailmask                               the last 160 tokens and which of them are trainable
and lists, one behind the other (<name>_off says where each response begins; token numbers sorted, stored as differences):
    view      tokens in prompt or response before the last trainable token      rare_first   their first place, rare tokens only
    own       trainable tokens                   push, count   sum of 1 - p over the places of each, how often it was written
    behind    tokens that stand only behind the last trainable token
Needs pyarrow, 1 GB of memory, 0.4 GB of disk, forty minutes. Lost connections are taken up again; if the program itself is stopped,
it begins at the front (the archive is one compressed piece), but responses that are stored already are not parsed again."""

import collections
import glob
import os
import re
import sys
import time

import numpy as np
from common import V, W
from flow import archive
from parse import one

OUT, TAIL = W + "blk/", 160
os.makedirs(OUT, exist_ok=True)
flow, z = archive(sys.argv[1] if len(sys.argv) > 1 else None)


class End(Exception):
    pass


def more(n):
    try:
        return z.read(n)
    except OSError as e:
        if flow is None:
            raise End() from e  # a copy that is cut off
        print("stream error", str(e)[:200], flush=True)
        raise


buf, at, total = b"", 0, 0


def take(n):
    """next n bytes of the unpacked stream"""
    global buf, at, total
    if len(buf) - at >= n:
        x = buf[at : at + n]
        at += n
        total += n
        return x
    parts, have = [buf[at:]], len(buf) - at
    while have < n:
        y = more(max(n - have, 4 << 20))
        if not y:
            raise End()
        parts.append(y)
        have += len(y)
    buf = b"".join(parts)
    at = n
    total += n
    return buf[:n]


def skip(n):
    global buf, at, total
    total += n
    if len(buf) - at >= n:
        at += n
        return
    n -= len(buf) - at
    buf, at = b"", 0
    while n > 0:
        y = more(4 << 20)
        if not y:
            raise End()
        if len(y) > n:
            buf, at = y, n
        n -= len(y)


def octal(b):
    return int.from_bytes(b[1:], "big") if b[0] & 0x80 else int(b.split(b"\0")[0].strip() or b"0", 8)


STAT = {"COMPLETED": 0, "TRUNCATED": 1}
done = set()
for f in glob.glob(OUT + "*.npz"):
    with np.load(f) as q:
        done |= set(q["num"].tolist())
opened = collections.OrderedDict()


def flag(ids):
    f = np.zeros(V + 1, bool)
    f[ids] = True
    return np.flatnonzero(f)


def delta(w):
    return np.diff(w, prepend=0).astype(np.uint32)


def keep(num, stamp, task, size, mtime, place, raw):
    d, ask, say, mask, logp = one(raw)
    g = lambda k: int(d.get(k, -1))
    counts = len(ask), len(say), mask.sum(), (~mask).sum()  # they must be those that the head of the file names
    wrong = int(any(n != g(f"{k} tokens") for n, k in zip(counts, ("Prompt", "Response", "Trainable", "Masked"))))
    st = d.get("Status", "?")
    if st not in STAT:
        STAT[st] = len(STAT)
        print("new status", st, flush=True)
    on = np.flatnonzero(mask)
    last = int(on[-1]) if len(on) else -1
    push = -np.expm1(np.minimum(logp, 0))
    if len(on):
        seen = np.concatenate([ask, say[:last]])
        view = flag(seen)
        first = np.full(V + 1, 65535, np.uint16)
        first[seen[::-1]] = np.minimum(np.arange(len(seen) - 1, -1, -1), 65535).astype(np.uint16)
        c = np.bincount(say[on], minlength=V)
        own = np.flatnonzero(c)
        p = np.bincount(say[on], push[on], minlength=V)[own]
        c = c[own]
    else:
        view = own = np.zeros(0, np.int64)
        p = c = np.zeros(0)
        first = np.full(V + 1, 65535, np.uint16)
    every = flag(np.concatenate([ask, say]))
    behind = np.setdiff1d(every, view, assume_unique=True)  # stand in the file, but never before the last trainable place
    tail = np.full(TAIL, -1, np.int32)
    tm = np.zeros(TAIL, bool)
    q = say[-TAIL:]
    tail[TAIL - len(q) :] = q
    tm[TAIL - len(q) :] = mask[-TAIL:]
    turns = int((np.diff(np.concatenate([[0], mask.astype(np.int8)])) == 1).sum())
    tim = d.get("timing", "")
    f = lambda k: float((re.search(k + r'": *([-\d.]+)', tim) or [0, "nan"])[1])
    row = dict(num=num, stamp=stamp, task=task, size=size, mtime=mtime, place=place, status=STAT[st])
    row |= dict(total=g("Total tokens"), prompt=g("Prompt tokens"), response=g("Response tokens"), ntrain=g("Trainable tokens"))
    row |= dict(
        records=g("num_records"), overflow=d.get("context_overflow") == "True", eval_ms=f("eval_time_ms"), total_ms=f("total_time_ms")
    )
    row |= dict(last=last, turns=turns, wrong=wrong, odd=d["odd"], sumlogp=float(logp[on].sum()), sumpush=float(push[on].sum()))
    row |= dict(
        maxid=int(max(ask.max(initial=0), say.max(initial=0))), other_timing=len(re.findall(r'"\w+":', tim)), tail=tail, tailmask=tm
    )
    opened.setdefault(num // 512, []).append(row | dict(_view=view, _own=own, _p=p, _c=c, _behind=behind, _first=first[view]))


def close(b):
    """write the responses of a block that have been read so far"""
    L = opened.pop(b)
    k = 0
    while os.path.exists(f"{OUT}{b:03d}_{k}.npz"):
        k += 1
    e = {}
    for key in L[0]:
        if key[0] != "_":
            e[key] = np.array([a[key] for a in L])
    off = lambda key: np.cumsum([0] + [len(a[key]) for a in L])
    cat = lambda key, f=lambda x: x: np.concatenate([f(a[key]) for a in L])
    n = np.bincount(cat("_view").astype(np.int64), minlength=V + 1)
    rare = n <= 16  # words that at most 16 responses of this file hold
    e["view_off"], e["own_off"], e["behind_off"] = off("_view"), off("_own"), off("_behind")
    for key in ("_view", "_own", "_behind"):
        x = cat(key, delta)
        e[key[1:]] = x.astype(np.uint16) if not len(x) or x.max() < 65536 else x  # differences of the sorted token numbers
    p = cat("_p").astype(np.float16)
    p[p < 1e-3] = 0
    q = (p.view(np.uint16).astype(np.uint32) + 8) & 0xFFF0  # 6 bits of the mantissa are enough (1.5%)
    e["push"] = q.astype(np.uint16).view(np.float16)
    e["count"] = np.minimum(cat("_c"), 255).astype(np.uint8)
    e["rare_first"] = cat("_first")[rare[cat("_view").astype(np.int64)]]  # in the order of view
    np.savez_compressed(f"{OUT}tmp.npz", **e)
    os.replace(f"{OUT}tmp.npz", f"{OUT}{b:03d}_{k}.npz")


t0, n, files, other, bad, name = time.time(), 0, 0, 0, 0, None
olog = open(OUT + "others.tsv", "w")
say_at = 0
try:
    while True:  # one member of the archive after the other: a head of 512 bytes, then its content
        h = take(512)
        if h == b"\0" * 512:
            continue
        size, typ = octal(h[124:136]), h[156:157]
        pad = (size + 511) // 512 * 512
        if typ == b"L":  # a long name stands in a member of its own
            name = take(pad)[:size].rstrip(b"\0").decode("utf8", "replace")
            continue
        folder = h[345:500].rstrip(b"\0").decode("utf8", "replace") + "/" if h[257:263] == b"ustar\0" and h[345] else ""
        nm = name or folder + h[:100].split(b"\0")[0].decode("utf8", "replace")
        name, mtime, place = None, octal(h[136:148]), n
        n += 1
        x = re.search(r"-swe-(.+)-([0-9a-f]{8})-(\d{12})-R(\d+)\.txt$", nm)
        if x and typ in (b"0", b"\0"):
            files += 1
            if int(x[4]) in done:
                skip(pad)
                continue
            raw = take(pad)[:size]
            try:
                keep(int(x[4]), int(x[3]), x[1] + "-" + x[2], size, mtime, place, raw)
            except Exception as e:
                bad += 1
                print("BAD", nm[-60:], type(e).__name__, str(e)[:80], flush=True)
            b = int(x[4]) // 512
            if b in opened:
                opened.move_to_end(b)
            while len(opened) > 4:
                close(next(iter(opened)))
        else:
            other += 1
            olog.write(f"{place}\t{nm}\t{size}\t{mtime}\t{typ.decode('latin1')}\n")
            skip(pad)
        if time.time() - say_at > 30:
            say_at = time.time()
            olog.flush()
            read, lost = (flow.at, flow.lost) if flow else (0, 0)
            print(f"{time.time() - t0:.0f} s, {files} responses, {other} others, {bad} bad, read {read / 1e9:.2f} GB,", end=" ")
            print(f"unpacked {total / 1e9:.1f} GB, lost connections {lost}, open {list(opened)}", flush=True)
except End:
    print("end of the stream", flush=True)
while opened:
    close(next(iter(opened)))
olog.close()
print(f"finished: {time.time() - t0:.0f} s, {files} responses, {other} others, {bad} bad, unpacked {total / 1e9:.2f} GB", flush=True)
