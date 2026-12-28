"""Which change did every response make to the source files, and how much of it is in the true fix?

    WORK=<folder> python changes.py 32           Repair-32B -> WORK/judge/patch_0.npz ... patch_7.npz
    WORK=<folder> python changes.py 30           both Repair-30B runs -> WORK/judge/patch30_0.npz ... patch30_7.npz

The change is rebuilt from the old files of the public task set (R2E-Gym-Subset) and from the edits that the tool confirmed. Nothing of the
responses is executed. No reward and no checkpoint is read. The editor of Repair-32B strips blanks at both ends of the old and the new text (seen in
its own answers), so the same is done here; that of the other runs takes them as they are.

Reads  WORK/judge/txt/ or txt30/ (texts32.py, texts30.py), the task set (eight parquet files, only the columns that are needed)
Writes one file for each file of the task set. One entry is one response:
    id        running number; for the 30B runs: run x 1,000,000 + (step - 1) x 512 + place         key   name of its task (30B only)
    F, names  24 numbers about the change: is it the true fix, nothing changed, edits that did not fit, share of the places, lines and tokens
              of the true fix that it has, and the other way round, size ...
    sig       checksum of the change: equal numbers = the same final code
    at        where its entries begin in bag, weight: hashed lines, places and tokens of the change, and how much each counts
The task set is read at a fixed revision. 2 GB of memory, eight minutes."""

import collections
import difflib
import glob
import gzip
import json
import os
import re
import sys
import time
import zlib

import numpy as np
import pyarrow.parquet as pq
from judge_files import H
from far import Far

TASKS = "https://huggingface.co/datasets/R2E-Gym/R2E-Gym-Subset/resolve/2e8108ff942f24fcb5686badfaf7f9a8808566d5/data/train-{:05d}-of-00008.parquet"
TEST = re.compile(r"(^|/)tests?(/|_)|(^|/)test_[^/]*\.py$|_test\.py$|/tests\.py$|(^|/)conftest\.py$")
SRC = re.compile(r"\.(pyx?|pxd|pyi|c|h|cpp|src|in)$")
TOK = re.compile(r"[A-Za-z_]\w*|\d+\.?\d*|[^\w\s]")
DEF = re.compile(r"^(\s*)(?:async\s+)?(def|class|cdef|cpdef)\b[^\w]*([\w ]*?)(\w+)\s*[\(:]")
LOOSE = str.maketrans("", "", " \t\r\n\"'(),\\")
NAMES = (
    "equal unchanged misfit shell other_source test_files made failed_edits files_hit place_rec place_pre func_j line_rec line_pre "
    "gone_rec gone_pre tok_rec tok_pre new_rec need_rec size_add size_gone size_gap extra_tok"
).split()
h = lambda s: zlib.crc32(s.encode("utf8", "replace"))


class Raw(str):
    """a text that keeps its blanks when replay() strips it"""

    def strip(s, *a):
        return s


def clean(l):
    """a line without its comment, for comparison"""
    if "#" in l:
        x = l.lstrip()
        if x[:1] == "#":
            return ""
        i = l.rfind(" #")
        if i >= 0 and '"' not in l[i:] and "'" not in l[i:]:
            l = l[:i]
    return l.rstrip()


def change(a, b):
    """lines of a that go, places in a where something new stands, lines of b that come; comments and blank lines apart"""
    A, B = a.split("\n"), b.split("\n")
    i, j, m = 0, 0, min(len(A), len(B))
    while i < m and A[i] == B[i]:
        i += 1
    while j < m - i and A[len(A) - 1 - j] == B[len(B) - 1 - j]:
        j += 1
    x, y = A[i : len(A) - j], B[i : len(B) - j]
    gone, place, come = [], [], []
    if len(x) * len(y) > 4_000_000:
        ops = [("replace", 0, len(x), 0, len(y))]
    else:
        ops = difflib.SequenceMatcher(None, x, y, autojunk=False).get_opcodes()
    for t, p, q, r, s in ops:
        if t == "equal":
            continue
        g = [(i + k, clean(x[k])) for k in range(p, q)]
        g = [(k, l) for k, l in g if l.strip()]
        c = [l for l in map(clean, y[r:s]) if l.strip()]
        if [l.translate(LOOSE) for _, l in g] == [l.translate(LOOSE) for l in c]:
            continue
        gone += g
        come += c
        place += [k for k, _ in g] or [i + p]
    return gone, place, come


def owners(a):
    """for every line of the old file the innermost function or class"""
    st, o = [], []
    for l in a.split("\n"):
        if l.strip():
            ind = len(l) - len(l.lstrip())
            while st and st[-1][0] >= ind and not l.lstrip().startswith((")", "]", "}")):
                st.pop()
            m = DEF.match(l)
            if m:
                st.append((ind, m[4]))
        o.append(".".join(x[1] for x in st))
    return o


def replay(ed, old):
    """the edits of a response, one after the other, on the old files -> new files, and counts of what did not fit"""
    now, hist = dict(old), {p: [] for p in old}
    other, extra, mis, tests, made, failed = collections.Counter(), [], 0, 0, 0, 0
    for cmd, path, o, nw, line, ok in ed:
        p = re.sub(r"^/?testbed/", "", path.strip()).lstrip("/")
        if not ok:
            failed += 1
            continue
        if cmd == "create":
            made += 1
            continue
        if p not in now:
            scratch = re.search(r"repro|debug|check|demo|example|verify|tmp|test", p.lower())
            if TEST.search(p):
                tests += 1
            elif (SRC.search(p) and "/" in p) or (p.endswith(".py") and not scratch):
                other[p] += 1
                extra.append((p, o, nw))
            continue
        if cmd == "undo_edit":
            if hist[p]:
                now[p] = hist[p].pop()
            continue
        s = now[p]
        b = nw.strip().expandtabs()
        if cmd == "str_replace":
            a = o.strip().expandtabs()
            s2 = s if a and s.count(a) == 1 else s.expandtabs()
            if not a or s2.count(a) != 1:
                mis += 1
                continue
            hist[p].append(s)
            now[p] = s2.replace(a, b, 1)
        elif cmd == "insert":
            try:
                k = int(line)
            except ValueError:
                mis += 1
                continue
            L = s.split("\n")
            hist[p].append(s)
            now[p] = "\n".join(L[:k] + b.split("\n") + L[k:])
    return now, mis, other, tests, made, failed, extra


def bag(files, old, new, own):
    """net tokens, hashed lines, places, functions of a change {path: ...}"""
    add, rem, la, lr = (collections.Counter() for _ in range(4))
    pl, fn, sig, na, nr = set(), set(), [], 0, 0
    for p in files:
        if new[p] == old[p]:
            continue
        g, k, c = change(old[p], new[p])
        if not g and not c:
            continue
        for _, l in g:
            rem.update(TOK.findall(l))
            lr[p + l.translate(LOOSE)] += 1
        for l in c:
            add.update(TOK.findall(l))
            la[p + l.translate(LOOSE)] += 1
        pl |= {(p, x) for x in k}
        o = own[p]
        fn |= {(p, o[min(x, len(o) - 1)]) for x in k}
        na += len(c)
        nr += len(g)
        sig.append((p, tuple(k), "".join(l.translate(LOOSE) for l in c)))
    return dict(add=add - rem, rem=rem - add, la=la, lr=lr, pl=pl, fn=fn, na=na, nr=nr, sig=h(json.dumps(sorted(sig))) if sig else 0)


def share(a, b):
    n = sum(b.values())
    return sum((a & b).values()) / n if n else 1.0


def near(a, b, w=3):
    """share of the places b that lie within w lines of a place in a"""
    if not b:
        return 1.0
    d = {(p, x + e) for p, x in a for e in range(-w, w + 1)}
    return sum(z in d for z in b) / len(b)


def compare(c, R, sh, replayed, extra):
    """the 24 numbers of NAMES: change c of a response against the true fix R"""
    _, mis, other, tests, made, failed, _ = replayed
    files = {x[0] for x in R["pl"]}
    hit, u, new, need, got = len({x[0] for x in c["pl"]} & files), c["fn"] | R["fn"], R["newtok"], R["need"], c["add"]
    return [
        c["sig"] != 0 and c["sig"] == R["sig"],
        c["sig"] == 0 and not other,
        mis,
        sh,
        len(other),
        tests,
        made,
        failed,
        hit / max(len(files), 1),
        near(c["pl"], R["pl"]),
        near(R["pl"], c["pl"]) if c["pl"] else 0.0,
        len(c["fn"] & R["fn"]) / max(len(u), 1),
        share(c["la"], R["la"]),
        share(R["la"], c["la"]) if c["la"] else 0.0,
        share(c["lr"], R["lr"]),
        share(R["lr"], c["lr"]) if c["lr"] else 0.0,
        share(got, R["add"]),
        share(R["add"], got) if got else 0.0,
        sum(t in got for t in new) / len(new) if new else 1.0,
        sum(t in got for t in need) / len(need) if need else 1.0,
        np.log1p(c["na"]),
        np.log1p(c["nr"]),
        abs(np.log1p(c["na"]) - np.log1p(R["na"])),
        np.log1p(sum(extra.values())),
    ]


def task(content):
    """a row of the task set -> old source files, functions of their lines, the true fix"""
    L = []
    for fd in json.loads(content).get("file_diffs", []):
        path = ((fd.get("header") or {}).get("file") or {}).get("path") or fd.get("path") or ""
        L.append((path, fd.get("old_file_content") or "", fd.get("new_file_content") or ""))
    source = [z for z in L if not TEST.search(z[0]) and SRC.search(z[0])]
    old, new = {z[0]: z[1] for z in source}, {z[0]: z[2] for z in source}
    own = {z: owners(old[z]) for z in old}
    R = bag(list(old), old, new, own)
    have = {t for z in old.values() for t in TOK.findall(z)}
    in_tests = {t for path, _, after in L if TEST.search(path) for t in TOK.findall(after)}
    R["newtok"] = [t for t in R["add"] if t not in have]
    R["need"] = [t for t in R["newtok"] if t in in_tests and re.match(r"[A-Za-z_]\w\w", t)]
    return old, own, R


def response(ed, sh, old, own, R):
    """-> the 24 numbers, checksum of the change, its hashed entries with their weights"""
    replayed = replay(ed, old)
    now, _, other, _, _, _, extra = replayed
    c = bag(list(old), old, now, own)
    ex = collections.Counter()
    for _, _, new in extra:
        ex.update(TOK.findall(new))
    sig = h(str(c["sig"]) + "|" + json.dumps([(p, n.translate(LOOSE)) for p, _, n in extra])) if (c["sig"] or extra) else 0
    g = (
        [(h("A" + l), 2.0) for l in c["la"]]
        + [(h("R" + l), 1.0) for l in c["lr"]]
        + [(h("t" + t), min(n, 3) * 0.5) for t, n in c["add"].items()]
        + [(h("g" + t), min(n, 3) * 0.3) for t, n in c["rem"].items()]
        + [(h("F" + p + "." + f), 1.0) for p, f in c["fn"]]
        + [(h("O" + p), 1.0) for p in other]
        + [(h("o" + t), min(n, 3) * 0.3) for t, n in ex.items()]
    )
    return compare(c, R, sh, replayed, ex), sig, g


def norm(s):
    """checksum of the text of a task, blanks and tags apart (as `issue` in texts30.py)"""
    return zlib.crc32(re.sub(r"\s+", " ", re.sub(r"\[/?ISSUE\]", "", s)).strip().encode())


if __name__ == "__main__":
    set30, by, t0 = sys.argv[1] == "30", collections.defaultdict(list), time.time()
    if set30:
        for f in sorted(glob.glob(H + "txt30/[12]_*.json.gz")):
            first = int(os.path.basename(f)[0]) * 1000000 + (int(f[-11:-8]) - 1) * 512
            for j, d in enumerate(json.load(gzip.open(f, "rt"))):
                by[d["issue"]].append((first + j, zlib.compress(json.dumps(d["ed"]).encode(), 3), d["nsh"]))
    else:
        for f in sorted(glob.glob(H + "txt/[0-9]*.json.gz")):
            for k, d in json.load(gzip.open(f, "rt")).items():
                by[d["task"]].append((int(k), zlib.compress(json.dumps(d["ed"]).encode(), 3), d["nsh"]))
    print(len(by), "tasks,", sum(map(len, by.values())), "responses", flush=True)
    columns = ["repo_name", "commit_hash", "problem_statement", "parsed_commit_content"]
    for q in range(8):
        dst = H + (f"patch30_{q}.npz" if set30 else f"patch_{q}.npz")
        if os.path.exists(dst):
            continue
        ID, F, SIG, BA, BW, BO, KEY = [], [], [], [], [], [0], []
        for b in pq.ParquetFile(Far(TASKS.format(q))).iter_batches(batch_size=12, columns=columns, use_threads=False):
            for repo, commit, issue, content in zip(*(b[c].to_pylist() for c in columns)):
                name = f"{repo}-{commit[:8]}"
                key = norm(issue) if set30 else name
                if key not in by:
                    continue
                old, own, R = task(content)
                for k, ed, sh in by.pop(key) if set30 else by[key]:
                    ed = json.loads(zlib.decompress(ed))
                    if set30:  # -1: a file that the response had made itself
                        ed = [[c, p, Raw(o), Raw(n), line, ok] for c, p, o, n, line, ok in ed if ok >= 0]
                    numbers, sig, g = response(ed, sh, old, own, R)
                    ID.append(k)
                    F.append(numbers)
                    SIG.append(sig)
                    KEY.append(name)
                    BA += [z[0] for z in g]
                    BW += [z[1] for z in g]
                    BO.append(len(BA))
        out = dict(id=np.array(ID), F=np.array(F, np.float32), names=np.array(NAMES), sig=np.array(SIG, np.int64), at=np.array(BO))
        out |= dict(bag=np.array(BA, np.uint32), weight=np.array(BW, np.float16), key=np.array(KEY))
        np.savez_compressed(dst, **out)
        print(f"file {q}: {len(ID)} responses, {time.time() - t0:.0f} s", flush=True)
