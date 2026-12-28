"""The library of the naming program: every prompt and every tool output of the logs, as lists of rare words with a name.

    WORK=<folder> python text_library.py steps 1:1-200 2:1-130        WORK/names/steps/<run>_<step>.npz
    WORK=<folder> python text_library.py tables                       WORK/names/view_1.npz, view_2.npz, wrote_1.npz, library.npz

Reads   WORK/library (from_public_files/library.py), WORK/held (held_words.py), WORK/logs (programs/full_weights/compact_log.py), WORK/input_rows
Needs   numpy, 3 GB of memory for the tables, half an hour. The library of the study held 245 of the 329 steps,
        all of the first run and 46 of the second

steps   dk kind (0 prompt, 1 file, 2 command), dn name, dg prompt of the first response, dl length in tokens, da responses with this text, dt
        trained responses that had it in view, dr the first of them, do/dw its words; sn, sv, sc = names of everything that trained
        responses had in view, tokens summed over the viewers, viewers; pw, pi = pairs (word, trained response) for rows that moved in this
        interval or the next. Equal texts (same name, same words) stand there once
view    T[step] one bit per word, in view of a trained response; A[step] in any text of the step; src 1 = all words, 2 = only kept ones
wrote   W[step] one bit per word, written by a trained response of the first run with a sum of 1 - p above .02"""

import gzip
import json
import posixpath
import re
import sys

import numpy as np

from tables import LAST, NAMES, RUN, SAVED, WORK, V, bits, load, used

LIMIT, MIN = 0.72, 4  # a word is rare if its row moves in at most this share of all intervals; words that a text must have
SHOW, MAIL = re.compile(r"^(cat|head|tail|nl|less|more|sed)\b"), re.compile(r"\S+@\S+\.\w+")


def norm(p, d="/testbed"):
    p = p.strip().strip("'\"")
    p = posixpath.normpath(p if p.startswith("/") else posixpath.join(d, p))
    return p[9:] if p.startswith("/testbed/") else p


def leave_folder(cmd):
    """a command after its leading `cd`, and the folder it then runs in"""
    d = "/testbed"
    while m := re.match(r"cd ([^&;|]+?) ?(&&|;) ?(.*)", cmd):
        d = norm(m[1], d) if norm(m[1], d).startswith("/") else "/" + norm(m[1], d)
        d = d if d.startswith("/testbed") or m[1].strip().startswith("/") else "/testbed" + d
        cmd = m[3]
    return cmd, d


def name_of(text):
    """(kind, name) of the text that a tool call brings on the screen"""
    c = re.search(r"<tool_call>(.*?)(</tool_call>|$)", text, re.S)
    if not c:
        return 2, "no call"
    try:
        o = json.loads(c[1])
        tool, g = str(o.get("name")), o.get("arguments")
        g = json.loads(g) if isinstance(g, str) else g
        cmd, path = g.get("command"), g.get("path")
    except (ValueError, AttributeError, TypeError):
        m = re.search(r'"name":\s*"(\w+)"', c[1])
        tool = m[1] if m else "?"
        m = re.search(r'"command":\s*"((?:[^"\\]|\\.)*)', c[1])
        cmd = m[1] if m else ""
        m = re.search(r'"path":\s*"([^"]+)"', c[1])
        path = m[1] if m else None
    if path and "editor" in tool:
        return 1, "file " + norm(str(path))[:160]
    cmd, d = leave_folder(re.sub(r"\s+", " ", cmd if isinstance(cmd, str) else json.dumps(cmd)).strip())
    first, rest = cmd.split("|")[0].strip(), [x.strip().split(" ")[0] for x in cmd.split("|")[1:]]
    if SHOW.match(first) and all(x in ("head", "tail", "nl", "cat", "sed", "less") for x in rest) and not re.search(r"[<>;&`$]", first):
        a = [
            x
            for x in re.findall(r"'[^']*'|\"[^\"]*\"|\S+", first)[1:]
            if not x.startswith("-") and re.search(r"[/.]", x) and not re.fullmatch(r"['\"]?[\d,$p;+ ]+['\"]?", x)
        ]
        if len(a) == 1:
            return 1, "file " + norm(a[0], d)[:160]
    return 2, "run " + MAIL.sub("<mail>", cmd)[:160]


def short(k):
    """a call as library.py writes it -> (kind, name)"""
    x = k.split(" | ")
    call = lambda tool, **a: "<tool_call>" + json.dumps(dict(name=tool, arguments=a)) + "</tool_call>"
    if k == "no call":
        return 2, "no call"
    if x[0] in ("view", "create", "str_replace", "insert", "undo_edit") and len(x) >= 3:
        return name_of(call("str_replace_editor", command=x[0], path=x[1]))
    if x[0] == "unread":
        return name_of("<tool_call>" + k[9:] + "</tool_call>")
    return name_of(call(x[0], command=k[len(x[0]) + 3 :]))


def useful_words():
    """words whose row can be listed at all: it moved first after the first interval, or began to move again"""
    moved, n, C = np.zeros(V, int), 0, np.zeros(V, bool)
    for r in (1, 2):
        d, _ = load(r)
        moved += (d > 0).sum(0)
        n += len(d)
        before = np.cumsum(d > 0, 0)
        C |= ((d[1:] > 0) & (before[:-1] == 0)).any(0) | ((d[:-1] == 0) & (d[1:] > 2)).any(0)
        once = sum(bits(np.load(WORK / f"held/{RUN[r]}_{s:03d}.npz")["heldT"]).astype(int) for s in range(1, 11))
        C |= (d[0] > 0) & (once == 1)
    return C


def repositories():
    """hash of a prompt -> number of its repository"""
    out = {}
    for r in (1, 2):
        for f in sorted((WORK / "held").glob(f"{RUN[r]}_*.npz")):
            h = np.load(WORK / f"logs/own_{r}_{f.stem[-3:]}.npz")["ph"]
            out.update({int(a): int(b) for a, b in zip(h, np.load(f)["repo"]) if b >= 0})
    return out


def one(run, s, C, d, places):
    with np.load(WORK / f"library/{RUN[run]}_{s:03d}.npz") as z:
        L = {k: z[k] for k in z.files}
    keys = json.loads(gzip.open(WORK / f"library/{RUN[run]}_{s:03d}.json.gz", "rt").read())
    with np.load(WORK / f"logs/own_{run}_{s:03d}.npz") as z:
        h, plen, rlen = z["ph"], z["plen"], z["rlen"]
    resp, key, a, b, at, tok, end, tr, g, own = (L[k] for k in ("resp", "key", "a", "b", "at", "tok", "end", "trained", "g", "own"))
    assert (rlen == L["size"]).all()
    n, names, docs, seen = len(own), {}, {}, {}
    vis = tr[resp] & (a < end[resp])
    useful = np.bincount(np.repeat(np.arange(len(resp)), np.diff(at))[C[tok]], minlength=len(resp))
    keep = (useful >= MIN) | (vis & (useful >= 2))
    name = lambda k: names[k] if k in names else names.setdefault(k, short(keys[k]))

    def add(kind, name, w, length, i, viewed):
        e = docs.setdefault((name, w.tobytes()), [kind, w, length, i, 0, 0, -1])
        e[4] += 1
        if viewed:
            e[5] += 1
            e[6] = i if e[6] < 0 else e[6]

    for q in np.flatnonzero(keep):
        kind, x = name(int(key[q]))
        add(kind, x, tok[at[q] : at[q + 1]].astype(np.uint32), int(b[q] - a[q]), int(resp[q]), bool(vis[q]))
    for q in np.flatnonzero(vis):
        z = seen.setdefault(name(int(key[q]))[1], [0, 0])
        z[0] += int(b[q] - a[q])
        z[1] += 1
    j, J = (s - 1) // 10, len(d)
    now = (d[j] > 0) | ((d[j + 1] > 0) if j + 1 < J else False)
    pw, pi, view = [], [], np.zeros(V, bool)
    lo, hi = np.searchsorted(resp, np.arange(n)), np.searchsorted(resp, np.arange(n), "right")
    for i in range(n):
        w, x = L["ask_tok"][L["ask_at"][i] : L["ask_at"][i + 1]], f"prompt {int(h[i]):016x}"
        if C[w].sum() >= MIN or tr[i]:
            add(0, x, np.sort(w).astype(np.uint32), int(plen[i]), i, bool(tr[i]))
        if tr[i]:
            z = seen.setdefault(x, [0, 0])
            z[0] += int(plen[i])
            z[1] += 1
            e = np.zeros(V, bool)
            e[w] = True
            e[L["own_tok"][L["own_at"][i] : L["own_at"][i + 1]]] = True
            for q in range(lo[i], hi[i]):
                if vis[q]:
                    e[tok[at[q] : at[q + 1]]] = True
            view |= e
            q = np.flatnonzero(e & now)
            pw.append(q)
            pi.append(np.full(len(q), i))
    every = sorted({k[0] for k in docs} | set(seen))
    number, E = {x: k for k, x in enumerate(every)}, list(docs.items())
    differences = lambda w: np.diff(w.astype(np.int64), prepend=0).astype(np.uint32)
    pw, pi = np.concatenate(pw), np.concatenate(pi)
    o = np.lexsort((pi, pw))
    place = np.full(g.max() + 1, -1, np.int8)
    for i in range(n):
        place[g[i]] = places.get(int(h[i]), -1)
    column = lambda i, kind: np.array([e[i] for _, e in E], kind)
    return dict(
        g=g.astype(np.int16),
        right=L["right"],
        own=own.astype(np.int32),
        last=end.astype(np.int32),
        plen=plen,
        rlen=rlen,
        trained=tr,
        ph=h,
        repo=place,
        view=int((plen + end)[tr].sum()),
        heldT=np.packbits(view),
        pw=differences(pw[o]),
        pi=pi[o].astype(np.uint16),
        dk=column(0, np.uint8),
        dn=np.array([number[k[0]] for k, _ in E], np.uint32),
        dg=np.array([g[e[3]] for _, e in E], np.int16),
        dl=column(2, np.uint32),
        da=column(4, np.uint16),
        dt=column(5, np.uint16),
        dr=column(6, np.int16),
        do=np.cumsum([0] + [len(e[1]) for _, e in E]).astype(np.uint32),
        dw=np.concatenate([differences(e[1]) for _, e in E]),
        names=np.frombuffer("\n".join(x.replace("\n", " ") for x in every).encode(), np.uint8),
        sn=np.array([number[x] for x in seen], np.uint32),
        sv=np.array([v[0] for v in seen.values()], np.int64),
        sc=np.array([v[1] for v in seen.values()], np.int32),
    )


def steps(*jobs):
    (NAMES / "steps").mkdir(parents=True, exist_ok=True)
    C, places = useful_words(), repositories()
    for job in jobs:
        run, x = job.split(":")
        run, x = int(run), [int(y) for y in x.split("-")]
        d = load(run)[0]
        for s in range(x[0], x[-1] + 1):
            if (run, s) != (1, 50):
                np.savez_compressed(NAMES / f"steps/{run}_{s:03d}.npz", **one(run, s, C, d, places))
                print(run, s, flush=True)


def tables():
    kept = np.packbits(np.load(WORK / "library/keep.npy")[:V])
    for r, last in LAST.items():
        T, A, src = np.zeros((last + 1, SAVED), np.uint8), np.zeros((last + 1, SAVED), np.uint8), np.zeros(last + 1, np.int8)
        for s in range(1, last + 1):
            full, short_ = WORK / f"held/{RUN[r]}_{s:03d}.npz", NAMES / f"steps/{r}_{s:03d}.npz"
            if full.exists():
                with np.load(full) as z:
                    T[s], A[s], src[s] = z["heldT"], z["heldA"], 1
            elif short_.exists():
                T[s], src[s] = np.load(short_)["heldT"], 2
        np.savez_compressed(NAMES / f"view_{r}.npz", T=T, A=A, src=src, kept=kept)
    W = np.zeros((201, SAVED), np.uint8)
    for s in range(1, 201):
        if s != 50:
            with np.load(WORK / f"logs/own_1_{s:03d}.npz") as z:
                tr = used(1, z["score"] > 0.5, z["grp"].astype(int), z["nown"])
                q = tr[z["a"]]
                W[s] = np.packbits(np.bincount(z["w"][q], z["d"][q], V)[:V] > 0.02)
    np.savez_compressed(NAMES / "wrote_1.npz", W=W)
    names, number, ptr, out = [], {}, [0], {k: [] for k in ("tok", "run", "step", "kind", "name", "len", "ph", "repo", "many")}
    for r in LAST:
        for f in sorted((NAMES / "steps").glob(f"{r}_*.npz")):
            s = int(f.stem[-3:])
            with np.load(f) as z:
                z = {k: z[k] for k in z.files}
            h, mine = np.load(WORK / f"logs/own_{r}_{s:03d}.npz")["ph"], bytes(z["names"]).decode().split("\n")
            g, n, many = z["g"].astype(int), len(z["dk"]), np.diff(z["do"].astype(int))
            first = np.full(g.max() + 1, -1)
            first[g[::-1]] = np.arange(len(g))[::-1]
            w, start = np.cumsum(z["dw"].astype(np.int64)), z["do"][:-1].astype(int)
            w = w - np.repeat(np.where(start > 0, np.r_[0, w][start], 0), many)
            hp, idx = h[first[z["dg"]]], []
            for k in range(n):
                x = f"prompt {int(hp[k]):016x}" if z["dk"][k] == 0 else mine[z["dn"][k]]
                if x not in number:
                    number[x] = len(names)
                    names.append(x)
                idx.append(number[x])
            ptr += (ptr[-1] + np.cumsum(many)).tolist()
            for k, v in dict(
                tok=w.astype(np.uint32),
                run=np.full(n, r, np.uint8),
                step=np.full(n, s, np.uint8),
                kind=z["dk"],
                name=np.array(idx, np.uint32),
                len=z["dl"],
                ph=hp,
                repo=z["repo"][z["dg"]],
                many=z["da"],
            ).items():
                out[k].append(v)
    arrays = {k: np.concatenate(v) for k, v in out.items()}
    np.savez_compressed(
        NAMES / "library.npz", ptr=np.array(ptr, np.uint32), names=np.frombuffer("\n".join(names).encode(), np.uint8), **arrays
    )
    print("texts", len(ptr) - 1, "names", len(names))


if __name__ == "__main__":
    dict(steps=steps, tables=tables)[sys.argv[1]](*sys.argv[2:])
