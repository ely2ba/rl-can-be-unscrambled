"""What a reader can know about every response without any reward: one table of columns for each judge.

    WORK=<folder> python columns.py

Reads  WORK/judge/txt/, txt30/ (texts32.py, texts30.py), patch_*.npz, patch30_*.npz (changes.py), WORK/repair32/blk/ (repair32/walk.py),
       WORK/logs/ (compact_log.py) and, only to write steps and rewards beside the columns, WORK/truth32.npz (repair32/key.py)
Writes WORK/judge/columns32.npz: X, names = 57 columns for each running number of Repair-32B
       WORK/judge/columns.npz: all three runs, rows as judge_files.py says. X, names = 41 columns; step, prompt, set, y (reward), trained (has
       tokens with loss, or completed), there (its change could be rebuilt); and how alike the changes of all attempts at a task are:
       mem[mat[t] : mat[t + 1]] = rows of the attempts at task t, sim[sat[t] : sat[t + 1]] = their matrix of similarities (1 = same code)

The columns: the change against the true fix (24, changes.py); what the response's own runs of tests and scripts showed; calls, turns, lengths,
probabilities, time of the tests; and how many other attempts at the prompt, or at the task, made the same or a similar change.
Needs 1.5 GB of memory and two minutes."""

import glob
import gzip
import json
import time

import numpy as np
from judge_files import H, LAST, N, N32, OFFSET, WORK, truth32

EVIDENCE = (
    "runs bad_share last_kind last_ok last_tb last_test last_test_seen last_script fail_words ok_words timeouts views searches edits "
    "creates undos finish none turns think eval total final_len"
).split()
LENGTHS = "own_tokens response tokens surprise logp own_words".split()
SHORT = "runs bad_share last_ok last_tb last_test last_test_seen last_script fail_words ok_words edits creates turns own_tokens".split()
t0 = time.time()


def evidence(d):
    """what the calls of a response and the answers of its tools show, by name"""
    r, n = d["runs"], d["kinds"]
    last = r[-1] if r else [0, 0, 0, 0, 0, 0, 0, 0, ""]
    tests, scripts = ([x for x in r if x[0] == k] for k in (1, 2))
    calls = lambda *names: sum(n.get(a, 0) for a in names)
    return dict(
        runs=np.log1p(d["nruns"]),
        bad_share=sum(1 for x in r if x[1] != 0 or x[5]) / max(len(r), 1),
        last_kind=last[0],
        last_ok=float(last[1] == 0),
        last_tb=last[5],
        last_test=0.0 if not tests else 1.0 if tests[-1][3] == 0 and tests[-1][4] == 0 and tests[-1][1] == 0 else -1.0,
        last_test_seen=float(bool(tests)),
        last_script=0.0 if not scripts else 1.0 if scripts[-1][1] == 0 and not scripts[-1][5] else -1.0,
        fail_words=np.log1p(last[7]),
        ok_words=np.log1p(last[6]),
        timeouts=sum(1 for x in r if x[1] == -1),
        views=np.log1p(calls("view")),
        searches=np.log1p(calls("search")),
        edits=np.log1p(calls("str_replace", "insert")),
        creates=np.log1p(calls("create")),
        undos=calls("undo_edit"),
        finish=float(calls("finish") > 0),
        none=calls("none"),
        turns=np.log(max(d["turns"], 1)),
    )


def patches(files, row):
    """the changes of many responses behind each other: columns, checksum, first entry and number of entries, entries"""
    P = [np.load(f) for f in files]
    n = [len(p["bag"]) for p in P]
    begin = np.concatenate([p["at"][:-1] + b for p, b in zip(P, np.cumsum([0, *n]))])
    size = np.concatenate([np.diff(p["at"]) for p in P])
    numbers, sig, bag, weight = (np.concatenate([p[k] for p in P]) for k in ("F", "sig", "bag", "weight"))
    return row(np.concatenate([p["id"] for p in P])), numbers, sig, begin, size, bag, weight.astype(np.float32), P


def alike(rows, task, prompt, group, sig, start, size, bag, weight):
    """how alike are the changes of all attempts at a task? Cosine, entries weighted by how rare they are; the same checksum counts 1.
    -> four columns (same code and mean similarity, among the prompt and among the group), and the matrices as they are stored"""
    u, inv = np.unique(bag, return_inverse=True)
    v = weight * (np.log(max((size > 0).sum(), 1) / np.bincount(inv)).astype(np.float32) + 0.1)[inv]
    tid = np.unique(task, return_inverse=True)[1]
    o = rows[np.argsort(tid[rows], kind="stable")]
    cut = np.flatnonzero(np.r_[True, tid[o][1:] != tid[o][:-1], True])
    G, sim, sat, mat, col = np.zeros((len(task), 4), np.float32), [], [0], [0], np.full(len(u), -1)
    for a, b in zip(cut[:-1], cut[1:]):
        m = o[a:b]
        X = [inv[start[i] : start[i] + size[i]] for i in m]
        w = np.unique(np.concatenate(X))
        col[w] = np.arange(len(w))
        M = np.zeros((len(m), len(w) + 1), np.float32)
        for r, (i, x) in enumerate(zip(m, X)):
            if len(x):
                M[r, col[x]] = v[start[i] : start[i] + size[i]]
            else:
                M[r, -1] = 1.0  # nothing changed
        M /= np.sqrt((M**2).sum(1, keepdims=True))
        C, none = M @ M.T, size[m] == 0
        same = (sig[m][:, None] == sig[m][None]) & ((sig[m] != 0)[:, None] | (none[:, None] & none[None]))
        C = np.where(same, 1.0, np.minimum(C, 0.999))
        other = ~np.eye(len(m), dtype=bool)
        near, wide = (prompt[m][:, None] == prompt[m][None]) & other, (group[m][:, None] == group[m][None]) & other
        n1, n2 = np.maximum(near.sum(1), 1), np.maximum(wide.sum(1), 1)
        G[m] = np.stack([(same & near).sum(1) / n1, (same & wide).sum(1) / n2, (C * near).sum(1) / n1, (C * wide).sum(1) / n2], 1)
        sim.append(C.astype(np.float16).ravel())
        sat.append(sat[-1] + C.size)
        mat.append(mat[-1] + len(m))
    return G, dict(sim=np.concatenate(sim), sat=np.array(sat), mem=o, mat=np.array(mat))


def thirty_two():
    """the columns of Repair-32B -> X, names, name of the task, completed?"""
    there, done, task = np.zeros(N32, bool), np.zeros(N32, bool), np.full(N32, "", dtype="U40")
    A, L = np.zeros((N32, len(EVIDENCE)), np.float32), np.zeros((N32, len(LENGTHS)), np.float32)
    for f in sorted(glob.glob(H + "txt/[0-9]*.json.gz")):
        for k, d in json.load(gzip.open(f, "rt")).items():
            k = int(k)
            there[k], done[k], task[k] = True, d["done"], d["task"]
            more = dict(think=np.log1p(d["think"]), eval=np.log(max(d["eval"], 1.0)), total=np.log(max(d["total"], 1.0)))
            row = evidence(d) | more | dict(final_len=np.log1p(len(d["final"])))
            A[k] = [row[e] for e in EVIDENCE]
    for f in sorted(glob.glob(f"{WORK}/repair32/blk/*.npz")):
        with np.load(f) as b:
            i, nt = b["num"], np.maximum(b["ntrain"], 1)
            size = [np.log(nt), np.log(np.maximum(b["response"], 1)), np.log(np.maximum(b["total"], 1))]
            L[i] = np.stack([*size, b["sumpush"] / nt, b["sumlogp"] / nt, np.log1p(np.diff(b["own_off"]))], 1)
            if f.endswith("/000_0.npz"):  # block 0 stands behind the first file of the trainer in the archive
                there[i], done[i], task[i] = True, b["status"] == 0, b["task"]
    row, numbers, sig_, begin, size_, bag, weight, P = patches([H + f"patch_{q}.npz" for q in range(8)], lambda i: i)
    F, sig = np.full((N32, numbers.shape[1]), np.nan, np.float32), np.zeros(N32, np.int64)
    start, size = np.zeros(N32, np.int64), np.zeros(N32, np.int32)
    F[row], sig[row], start[row], size[row] = numbers, sig_, begin, size_
    one_run = np.zeros(N32, int)
    G, _ = alike(np.flatnonzero(there), np.where(there, task, ""), np.arange(N32) // 8, one_run, sig, start, size, bag, weight)
    names = P[0]["names"].tolist() + EVIDENCE + LENGTHS + "same_code_prompt same_code_task sim_prompt sim_task".split()
    X = np.concatenate([F, A, L, G], 1).astype(np.float32)
    np.savez(H + "columns32.npz", X=X, names=np.array(names))
    print("columns of Repair-32B", X.shape, f"{time.time() - t0:.0f} s", flush=True)
    return X, names, task, done


def all_three(X32, names32, task32, done32):
    X = np.full((N, 24 + len(SHORT)), np.nan, np.float32)
    X[:N32] = X32[:, [*range(24), *(names32.index(e) for e in SHORT)]]
    task, step, prompt = np.full(N, "", dtype="U40"), np.full(N, -1), np.full(N, -1, np.int64)
    y, trained, sig = np.full(N, np.nan, np.float32), np.zeros(N, bool), np.zeros(N, np.int64)
    task[:N32], prompt[:N32] = task32, np.arange(N32) // 8
    step[:N32], y[:N32] = truth32()
    trained[:N32] = done32 & (step[:N32] >= 1)
    for run in (1, 2):
        for st in range(1, LAST[run] + 1):
            if (run, st) == (1, 50):
                continue
            rows = json.load(gzip.open(H + f"txt30/{run}_{st:03d}.json.gz", "rt"))
            log = np.load(WORK / f"logs/own_{run}_{st:03d}.npz")
            j = OFFSET[run] + (st - 1) * 512 + np.arange(len(rows))
            assert len(rows) == len(log["score"]) and np.allclose([d["score"] for d in rows], log["score"])
            step[j], y[j], trained[j] = st, log["score"], log["nown"] > 0
            prompt[j] = 1000000 * run + st * 64 + log["grp"].astype(np.int64)
            for a, (d, n) in enumerate(zip(rows, log["nown"])):
                row = evidence(d) | dict(own_tokens=np.log(max(n, 1)))
                X[j[a], 24:] = [row[e] for e in SHORT]
    r0, _, s0, b0, n0, bag0, w0, _ = patches([H + f"patch_{q}.npz" for q in range(8)], lambda i: i)
    place = lambda i: np.array(OFFSET)[i // 1000000] + i % 1000000
    r1, numbers, s1, b1, n1, bag1, w1, P = patches([H + f"patch30_{q}.npz" for q in range(8)], place)
    X[r1, :24] = numbers
    task[r1] = np.concatenate([p["key"] for p in P])
    row, start, size = np.r_[r0, r1], np.zeros(N, np.int64), np.zeros(N, np.int32)
    sig[row], start[row], size[row] = np.r_[s0, s1], np.r_[b0, b1 + len(bag0)], np.r_[n0, n1]
    there, group = (task != "") & np.isfinite(X[:, 0]), np.searchsorted(OFFSET, np.arange(N), side="right") - 1
    bag, weight = np.r_[bag0, bag1], np.r_[w0, w1]
    G, matrices = alike(np.flatnonzero(there), np.where(there, task, ""), prompt, group, sig, start, size, bag, weight)
    names = names32[:24] + SHORT + "same_code_prompt same_code_set sim_prompt sim_set".split()
    out = dict(X=np.concatenate([X, G], 1), names=np.array(names), step=step, prompt=prompt, y=y, trained=trained, there=there)
    np.savez(H + "columns.npz", **out, set=group.astype(np.int8), **matrices)
    print("columns of the three runs", X.shape, len(matrices["mat"]) - 1, "tasks", f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    all_three(*thirty_two())
