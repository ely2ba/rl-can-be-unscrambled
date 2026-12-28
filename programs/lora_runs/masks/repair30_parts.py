"""Repair-30B, first run: the public log step by step, reduced to what the questions about its masks need.

    python repair30_parts.py 7 100        a minute and 2 GB of memory for a step

For the pairs (response, own token) of the file "log mean <step>.npz", in the same order: which share of the push lies inside tool calls, and
which in the last turn of the model. For every prompt the tool output, weighted with advantage / own length x 5000 (upper 16 bits of a
32-bit float).

reads   datasets/ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts on Hugging Face, revision below, single columns; WORK/masks/repos.json
        (repair_repositories.py); WORK/repair30/log mean <step>.npz (programs/full_weights/full.py fetch)
writes  WORK/masks/repair30_logs/r1_<step>.npz"""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # hub.py
import numpy as np
from columns import *

WORK = Path(os.environ.get("WORK", "work"))
HERE = f"{WORK}/masks/"
V, CALL = 151936, 151657
LOG, REVISION = "datasets/ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts", "85924b2b30fd6b62c9d33adf02fcc9cff1682087"
COLUMNS = ["group_uid", "step", "score", "input", "response_token_ids", "response_loss_mask", "rollout_log_probs"]


def repository(texts, prompt, known, names):
    """number of the repository of every prompt, found by the checksum of the issue in its text; -1 unknown"""
    out = np.full(prompt.max() + 1, -1, np.int8)
    for i, text in enumerate(texts):
        if out[prompt[i]] < 0:
            q = re.findall(r"<issue_description>\n?(.*?)\n?</issue_description>", text, re.S)
            q = max(q, key=len) if q else ""
            for form in (q, f"[ISSUE]\n{q}\n[/ISSUE]", q.replace("[ISSUE]", "").replace("[/ISSUE]", "")):
                k = known.get(hashlib.md5(re.sub(r"\s+", " ", form).strip().encode()).hexdigest()[:16])
                if k:
                    out[prompt[i]] = names.index(k)
                    break
    return out


def one(step, known, names):
    t = Far(f"{HUB}{LOG}/resolve/{REVISION}/data/step_{step:05d}.parquet").read(COLUMNS)
    assert set(t["step"].to_pylist()) == {step}
    flat = lambda c: (lambda a: (a.values.to_numpy(zero_copy_only=False), a.offsets.to_numpy()))(t[c].combine_chunks())
    (word, a), (M, m), (L, _) = flat("response_token_ids"), flat("response_loss_mask"), flat("rollout_log_probs")
    n = len(a) - 1
    assert (a == m).all()
    g = np.unique(np.array(t["group_uid"].to_pylist()), return_inverse=True)[1]
    right = np.array(t["score"].to_pylist(), np.float32) > 0.5
    S, K = np.bincount(g, right)[g], np.bincount(g)[g]
    R = repository(t["input"].to_pylist(), g, known, names)[g]
    own = np.array([np.count_nonzero(M[m[i] : m[i + 1]]) for i in range(n)], np.int32)
    with np.load(f"{WORK}/repair30/log mean {step}.npz") as z:
        stored = {k: z[k] for k in ("answer", "word", "push", "own", "group")}
    who, mine = np.repeat(np.arange(n, dtype=np.int16), np.diff(a)), M > 0
    start = mine.copy()
    start[1:] &= ~mine[:-1] | (who[1:] != who[:-1])
    turn = np.cumsum(start, dtype=np.int32) - 1  # turns of the model: runs of trained tokens
    o = np.flatnonzero(mine)
    wo, wd, tu = who[o].astype(np.int64), word[o].astype(np.int64), turn[o]
    push = 1 - np.exp(L[o].astype(np.float32))
    at_call = np.full(tu.max() + 1, len(word), np.int64)
    c = wd == CALL
    np.minimum.at(at_call, tu[c], o[c])
    call = o >= at_call[tu]
    last = np.full(n, -1)
    last[wo] = tu
    end = tu == last[wo]
    u, at = np.unique(wo * V + wd, return_inverse=True)
    total, in_call, in_last = (np.bincount(at, push * y) for y in (np.ones(len(o)), call, end))
    mixed = (S > 0) & (S < K) & (own > 0)  # the prompts from which the run learned
    use = mixed[u // V]
    assert (u[use] % V == stored["word"]).all() and np.abs(total[use] - stored["push"]).max() < 1e-2 and (own[mixed] == stored["own"]).all()
    share = lambda y: np.rint(255 * np.clip(y[use] / np.maximum(total[use], 1e-9), 0, 1)).astype(np.uint8)
    p = S / K
    pay = np.where(mixed, (right - p) / np.sqrt(np.maximum(p * (1 - p), 1e-9)) * 5000 / np.maximum(own, 1), 0)
    tool, tool_word, tool_at = [], [], [0]
    for j in range(g.max() + 1):
        v = np.zeros(V)
        for i in np.flatnonzero((g == j) & mixed):
            v += pay[i] * np.bincount(word[a[i] : a[i + 1]][~mine[a[i] : a[i + 1]]], minlength=V)
        k = np.flatnonzero(np.abs(v) > 1e-3)
        tool_word.append(k)
        tool.append(v[k])
        tool_at.append(tool_at[-1] + len(k))
    upper = lambda y: ((y.astype(np.float32).view(np.uint32) + 0x8000) >> 16).astype(np.uint16)
    count = lambda q: np.bincount(wo[q], minlength=n)[mixed].astype(np.int32)
    np.savez_compressed(
        f"{HERE}repair30_logs/r1_{step:03d}.npz",
        call=share(in_call),
        last=share(in_last),
        tool_at=np.array(tool_at),
        tool_word=np.concatenate(tool_word).astype(np.int32),
        tool=upper(np.concatenate(tool)),
        turns=np.bincount(who[start], minlength=n)[mixed].astype(np.int16),
        calls=np.bincount(who[start][at_call < len(word)], minlength=n)[mixed].astype(np.int16),
        repo=R[mixed],
        owncall=count(call),
        ownlast=count(end),
        toolwords=(np.diff(a) - own)[mixed].astype(np.int32),
    )


if __name__ == "__main__":
    os.makedirs(HERE + "repair30_logs", exist_ok=True)
    known = json.load(open(HERE + "repos.json"))
    for step in range(int(sys.argv[1]), int(sys.argv[2]) + 1):
        if step != 50 and not os.path.exists(f"{HERE}repair30_logs/r1_{step:03d}.npz"):  # the log of step 50 is lost
            one(step, known, sorted(set(known.values())))
            print("step", step, flush=True)
