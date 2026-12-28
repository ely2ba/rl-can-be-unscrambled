"""Which words did the texts of a step hold, and which had its trained responses in view?

    WORK=<folder> python held_words.py tasks               WORK/repositories.json: text of a task -> its repository
    WORK=<folder> python held_words.py first 1-49 51-100   WORK/held/first_<step>.npz
    WORK=<folder> python held_words.py second 1-130        WORK/held/second_<step>.npz

Reads the public logs (columns only, about 60 MB of a step), for tasks the public task set, and WORK/input_rows (moved_rows.py).
Needs numpy, pyarrow, 2 GB of memory and half a minute for a step. Run the steps in their order.

One entry per response:   g = prompt, repo = repository (index into the sorted names, -1 unknown), right = success, own = generated
                          tokens with loss, trained = used in training, by the rule of the run (public.py), long = tokens in all
One entry per word:       heldA = in any text of the step, prompt, response or tool output (one bit per word); heldT = in view of a
                          trained response before its last trained token; commonA, commonT = the same words, if four or more prompts
                          of two or more repositories hold them: such a word cannot lose all its texts when some responses are missing
Lists for the others:     wA, iA = word (as differences) and response, all pairs; wT, iT = the same for trained responses that had the
                          word in view. Lists hold only rows that move first in this interval or later, or that begin to move in it"""

import hashlib
import json
import re
import sys

import numpy as np

from public import TASKS, WORK, V, address, columns, flat, size_of, step_of_log, steps, trained

bits = lambda x: np.unpackbits(x)[:V].astype(bool)
differences = lambda w: np.diff(w, prepend=0).astype(np.uint32)
key_of = lambda text: hashlib.md5(re.sub(r"\s+", " ", text).strip().encode()).hexdigest()[:16]
COLUMNS = ["group_uid", "step", "score", "input", "prompt_token_ids", "response_token_ids", "response_loss_mask"]


def tasks():
    out = {}
    for i in range(8):
        url = address(TASKS, f"data/train-{i:05d}-of-00008.parquet")
        t = columns(url, ["repo_name", "problem_statement"], size_of(url)).to_pydict()
        out |= {key_of(text): name for name, text in zip(t["repo_name"], t["problem_statement"])}
    (WORK / "repositories.json").write_text(json.dumps(out))
    print(len(out), "tasks of", sorted(set(out.values())))


def repository(texts, group, known):
    """repository of every prompt, by the text of its task"""
    names, out = sorted(set(known.values())), np.full(group.max() + 1, -1, np.int8)
    for i, text in enumerate(texts):
        if out[group[i]] < 0:
            q = re.findall(r"<issue_description>\n?(.*?)\n?</issue_description>", text, re.S)
            q = max(q, key=len) if q else ""
            for form in (q, f"[ISSUE]\n{q}\n[/ISSUE]", q.replace("[ISSUE]", "").replace("[/ISSUE]", "")):
                if key_of(form) in known:
                    out[group[i]] = names.index(known[key_of(form)])
                    break
    return out


def one_step(run, s, t, known, moved, dead):
    """t: the log of the step as a table; moved[interval, row]; dead: words that an earlier step made common"""
    (P, p), (A, a), (M, m) = (flat(t, c) for c in ("prompt_token_ids", "response_token_ids", "response_loss_mask"))
    assert (a == m).all() and set(t["step"].to_pylist()) == {s}
    n, k = len(p) - 1, (s - 1) // 10
    group = np.unique(np.array(t["group_uid"].to_pylist()), return_inverse=True)[1]
    right = np.array(t["score"].to_pylist(), np.float32) > 0.5
    own = np.array([int((M[m[i] : m[i + 1]] > 0).sum()) for i in range(n)], np.int32)
    used, where = trained(run, right, group, own), repository(t["input"].to_pylist(), group, known)[group]
    first = np.where(moved.any(0), moved.argmax(0), -1)
    begins = moved[k] & ~moved[k - 1] if k else moved[k]
    flag, lists = np.zeros(V, bool), {"A": ([], []), "T": ([], [])}

    def collect(kind, i, *texts):
        for x in texts:
            flag[x] = True
        w = np.flatnonzero(flag)
        flag[w] = False
        lists[kind][0].append(w)
        lists[kind][1].append(np.full(len(w), i))

    for i in range(n):
        ask, say = P[p[i] : p[i + 1]], A[a[i] : a[i + 1]]
        collect("A", i, ask, say)
        if used[i]:
            collect("T", i, ask, say[: np.flatnonzero(M[m[i] : m[i + 1]])[-1]])
    out = {}
    for kind, (w, i) in lists.items():
        w, i = (np.concatenate(w), np.concatenate(i)) if w else (np.zeros(0, int), np.zeros(0, int))
        prompts = np.bincount(np.unique(w * 128 + group[i]) // 128, minlength=V)
        places = np.bincount(np.unique(w * 16 + (where[i] + 1)) // 16, minlength=V)
        common = (prompts >= 4) & (places >= 2)
        keep = ~common[w] & ((~dead[kind][w] & (first[w] >= k)) | begins[w])
        order = np.lexsort((i[keep], w[keep]))
        w_, i_ = w[keep][order], i[keep][order]
        out |= {f"held{kind}": np.packbits(np.bincount(w, minlength=V) > 0), f"common{kind}": np.packbits(common)}
        out |= {f"w{kind}": differences(w_), f"i{kind}": i_.astype(np.uint16)}
        dead[kind] |= common
    return dict(g=group.astype(np.int16), right=right, own=own, repo=where, trained=used, long=np.diff(p) + np.diff(a), **out)


def main(run, chosen):
    known = json.loads((WORK / "repositories.json").read_text())
    last = 200 if run == "first" else 130
    moved = np.stack([np.load(WORK / f"input_rows/{run}_{k:03d}.npz")["nch"] > 0 for k in range(10, last + 1, 10)])
    (WORK / "held").mkdir(parents=True, exist_ok=True)
    dead = {"A": np.zeros(V, bool), "T": np.zeros(V, bool)}
    for s in range(1, min(chosen)):
        if (WORK / f"held/{run}_{s:03d}.npz").exists():
            z = np.load(WORK / f"held/{run}_{s:03d}.npz")
            dead = {kind: dead[kind] | bits(z[f"common{kind}"]) for kind in dead}
    for s in chosen:
        z = one_step(run, s, step_of_log(run, s, COLUMNS), known, moved, dead)
        np.savez_compressed(WORK / f"held/{run}_{s:03d}.npz", **z)
        print(
            run,
            s,
            len(z["g"]),
            "responses, trained",
            int(z["trained"].sum()),
            "without a repository",
            int((z["repo"] < 0).sum()),
            flush=True,
        )


if __name__ == "__main__":
    if sys.argv[1] == "tasks":
        tasks()
    else:
        main(sys.argv[1], steps(sys.argv[1], sys.argv[2:]))
