"""Who had which file or command on the screen? Tables for the programs that work without the weights.

    WORK=<folder> python name_tables.py        WORK/names: table.npz, ask.npz, touch.npz, prompts.npz, kinds.npz, names.txt.gz

Reads   WORK/library (from_public_files/library.py: every tool call of every response), WORK/logs (hashes of the prompts)
Writes  names.txt.gz   one name per line, "file <path>" or "run <command>", without the folder /testbed
        table.npz      one row per step and name: st step (0 to 328: first run without step 50, then second), nm name, tr trained responses
                       that had it in view, tl tokens over all of them, any responses, mx the longest such text
        ask.npz        one row per step, prompt and name: st, ph prompt, nm, n responses, t trained ones with it in view
        touch.npz      one row per step and file: made = responses whose first touch creates the file, other = responses whose does not
        prompts.npz    st, ph, n = responses of every prompt
        kinds.npz      per name: folder, made, other (sums over all steps); a file with made >= other, made > 0 is a script of the model
Needs   numpy, 2 GB of memory, ten minutes"""

import gzip
import json
import re

import numpy as np

from tables import LAST, NAMES, RUN, WORK
from text_library import leave_folder, norm, short

INTO = re.compile(r"(?:>>?|\btee(?: -a)?)\s*([^\s;&|<>()\"']+|\"[^\"]+\"|'[^']+')")
NO_FOLDER = set(
    "Makefile README LICENSE LICENCE CHANGES CHANGELOG AUTHORS Dockerfile NEWS INSTALL COPYING VERSION TODO NOTICE CONTRIBUTORS Pipfile "
    "Jenkinsfile Vagrantfile CODEOWNERS MANIFEST HISTORY THANKS CONTRIBUTING PKG-INFO METADATA RECORD WHEEL INSTALLER LICENSES_bundled".split()
)


def made_by(call):
    """names of the files that a call writes into"""
    x = call.split(" | ")
    if x[0] == "create" and len(x) >= 3:
        return ["file " + norm(x[1])[:160]]
    if x[0] in ("view", "str_replace", "insert", "undo_edit", "unread") or call == "no call":
        return []
    cmd, d = leave_folder(re.sub(r"\s+", " ", call[len(x[0]) + 3 :]).strip())
    paths = [p.strip("'\"") for p in INTO.findall(cmd)]
    return ["file " + norm(p, d)[:160] for p in paths if not p.startswith(("/dev/", "&", "=")) and re.search(r"[A-Za-z]", p)]


def kinds(names, touch):
    """folders, and files that the model wrote itself"""
    is_file = [x.startswith("file ") for x in names]
    above = set()
    for x, f in zip(names, is_file):
        q = x[5:] if f else ""
        while "/" in q.strip("/"):
            q = q[: q.rstrip("/").rfind("/")]
            if q:
                above.add(q)
    folder = np.zeros(len(names), bool)
    for i, (x, f) in enumerate(zip(names, is_file)):
        if f:
            p = x[5:]
            last = p.rstrip("/").split("/")[-1]
            no_ending = "." not in last and last not in NO_FOLDER and last.split("-")[0] not in NO_FOLDER
            folder[i] = p in above or p in ("/testbed", "/", ".", "..") or no_ending
    made, other = (np.bincount(touch[:, 1], touch[:, k], len(names)).astype(np.int32) for k in (2, 3))
    return dict(folder=folder, made=made, other=other)


def main():
    names, number, table, ask, touch, prompts, steps = [], {}, [], [], [], [], []

    def index(x):
        if x not in number:
            number[x] = len(names)
            names.append(x)
        return number[x]

    for run, last in LAST.items():
        for s in range(1, last + 1):
            if (run, s) == (1, 50):
                continue
            with np.load(WORK / f"library/{RUN[run]}_{s:03d}.npz") as z:
                resp, key, a, b, end, tr, g = (z[k].astype(int) for k in ("resp", "key", "a", "b", "end", "trained", "g"))
            calls = json.loads(gzip.open(WORK / f"library/{RUN[run]}_{s:03d}.json.gz", "rt").read())
            h, st = np.load(WORK / f"logs/own_{run}_{s:03d}.npz")["ph"], len(steps)
            steps.append([run, s])
            u, n = np.unique(h, return_counts=True)
            prompts += [(st, int(x), int(c)) for x, c in zip(u, n)]
            name, made = [index(short(k)[1].replace("\n", " ")) for k in calls], [[index(x) for x in made_by(k)] for k in calls]
            seen, long = (tr[resp] > 0) & (a < end[resp]), b - a
            # per response and name, then per name
            u, at = np.unique(resp.astype(np.int64) << 32 | np.array(name)[key], return_inverse=True)
            r_, n_ = (u >> 32).astype(int), (u & (2**32 - 1)).astype(int)
            viewed, tokens, longest = np.bincount(at, seen) > 0, np.bincount(at, long * seen), np.zeros(len(u), int)
            np.maximum.at(longest, at, np.where(seen, long, 0))
            q, back = np.unique(n_, return_inverse=True)
            most = np.zeros(len(q), int)
            np.maximum.at(most, back, longest)
            table.append(
                np.c_[np.full(len(q), st), q, np.bincount(back, viewed), np.bincount(back, tokens), np.bincount(back), most].astype(int)
            )
            # per prompt and name
            u, back = np.unique(g[r_].astype(np.int64) << 32 | n_, return_inverse=True)
            prompt = np.zeros(g.max() + 1, np.int64)
            prompt[g] = h
            ask.append((np.full(len(u), st), prompt[u >> 32], u & (2**32 - 1), np.bincount(back), np.bincount(back, viewed).astype(int)))
            # first touch of a file by a response: does it create it?
            first, known, now = {}, set(), -1
            for r, k in zip(resp.tolist(), key.tolist()):
                if r != now:
                    known, now = set(), r
                for x, kind in [(x, 0) for x in made[k]] + [(name[k], 1)]:
                    if x not in known:
                        known.add(x)
                        first.setdefault(x, [0, 0])[kind] += 1
            touch.append(np.array([(st, x, m, o) for x, (m, o) in first.items() if names[x].startswith("file ")]))
            if st % 40 == 0:
                print(run, s, "names so far", len(names), flush=True)
    table, touch, prompts = np.concatenate(table), np.concatenate(touch), np.array(prompts, np.int64)
    save = lambda name, **arrays: np.savez_compressed(NAMES / f"{name}.npz", **arrays)
    save("table", **dict(zip(("st", "nm", "tr", "tl", "any", "mx"), table.T)))
    save("ask", **{k: np.concatenate([x[i] for x in ask]) for i, k in enumerate(("st", "ph", "nm", "n", "t"))})
    save("touch", **dict(zip(("st", "nm", "made", "other"), touch.T)))
    save("prompts", **dict(zip(("st", "ph", "n"), prompts.T)))
    save("kinds", **kinds(names, touch))
    (NAMES / "steps_of_table.json").write_text(json.dumps(steps))
    gzip.open(NAMES / "names.txt.gz", "wt").write("\n".join(names))
    print("steps", len(steps), "names", len(names), "rows", len(table))


if __name__ == "__main__":
    main()
