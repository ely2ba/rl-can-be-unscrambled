"""Which response opened which file? One row per response and file, for data/lost_step/opened_files.npz.

    WORK=<folder> python opens.py        WORK/names/opens.npz, paths.json, opens_steps.json

Reads   WORK/library (from_public_files/library.py)
Writes  st = number of the step in opens_steps.json ([run, step]), resp = response, path = number of the path in paths.json, vis = in view of a
        trained response (the output began before its last trained token), view = shown by the editor or by one plain command such as
        cat or head (0: an edit of the file), n = tokens of the longest such output
Needs   numpy, 2 GB of memory, five minutes"""

import gzip
import json
import posixpath
import re

import numpy as np

from tables import LAST, NAMES, RUN, WORK

SHOW, EDIT = {"cat", "head", "tail", "less", "more", "nl", "sed"}, {"create", "str_replace", "insert", "undo_edit"}


def clean(p, d="/testbed"):
    p = p.strip().strip("'\"")
    p = posixpath.normpath(p if p.startswith("/") else posixpath.join(d, p))
    return p[9:] if p.startswith("/testbed/") else p


def file_of(call):
    """a call as library.py writes it -> (path, 1 = shown or 0 = edited), or None"""
    p = call.split(" | ")
    if p[0] == "view" or p[0] in EDIT:
        return (clean(p[1]), int(p[0] == "view")) if len(p) > 1 and p[1] else None
    if len(p) < 2:
        return None
    c, d = " ".join(" | ".join(p[1:]).split()), "/testbed"
    while m := re.match(r"cd\s+(\"[^\"]*\"|'[^']*'|[^\s;&|]+)\s*(?:&&|;)\s*(.*)", c):
        e = m[1].strip("'\"")
        d, c = e if e.startswith("/") else posixpath.join(d, e), m[2]
    parts = c.split("|")
    w = re.findall(r"\"[^\"]*\"|'[^']*'|\S+", parts[0].strip())
    others = [(q.strip().split(" ") or [""])[0] for q in parts[1:]]
    if not w or w[0] not in SHOW or re.search(r"[<>;&`$]", parts[0]) or any(q not in SHOW for q in others):
        return None
    f = [q for q in w[1:] if not q.startswith("-") and ("/" in q or "." in q) and not re.fullmatch(r"['\"]?[\d,$p;+ ]+['\"]?", q)]
    return (clean(f[0], d), 1) if len(f) == 1 else None


def main():
    number, paths, out, steps = {}, [], [], []
    for r, last in LAST.items():
        for s in range(1, last + 1):
            if (r, s) == (1, 50):
                continue
            calls = json.loads(gzip.open(WORK / f"library/{RUN[r]}_{s:03d}.json.gz", "rt").read())
            with np.load(WORK / f"library/{RUN[r]}_{s:03d}.npz") as z:
                resp, key, a, b, end, tr = (z[k] for k in ("resp", "key", "a", "b", "end", "trained"))
            path, shown = np.full(len(calls), -1), np.zeros(len(calls), int)
            for i, call in enumerate(calls):
                y = file_of(call)
                if y:
                    if y[0] not in number:
                        number[y[0]] = len(paths)
                        paths.append(y[0])
                    path[i], shown[i] = number[y[0]], y[1]
            q = path[key] >= 0
            response = resp[q].astype(np.int64)
            seen = tr[response] & (a[q] < end[response])
            u, at = np.unique((response << 40) | (path[key][q] << 1) | shown[key][q], return_inverse=True)
            longest = np.zeros(len(u), int)
            np.maximum.at(longest, at, (b - a)[q])
            in_view = np.bincount(at, seen, len(u)) > 0
            out.append(np.c_[np.full(len(u), len(steps)), u >> 40, (u >> 1) & ((1 << 39) - 1), in_view, u & 1, longest])
            steps.append([r, s])
    o = np.concatenate(out)
    np.savez_compressed(
        NAMES / "opens.npz",
        st=o[:, 0].astype(np.int16),
        resp=o[:, 1].astype(np.int16),
        path=o[:, 2].astype(np.int32),
        vis=o[:, 3].astype(bool),
        view=o[:, 4].astype(bool),
        n=o[:, 5].astype(np.int32),
    )
    (NAMES / "paths.json").write_text(json.dumps(paths))
    (NAMES / "opens_steps.json").write_text(json.dumps(steps))
    print("rows", len(o), "paths", len(paths), "steps", len(steps))


if __name__ == "__main__":
    main()
