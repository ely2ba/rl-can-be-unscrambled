"""One small file for every step of the two Repair-30B logs: which tokens stood in the view of the model while it learned.

    WORK=<folder> python view_log.py 1 1 100            first run, steps 1 to 100
    WORK=<folder> python view_log.py 2 1 130            second run

The rows for reading (input embedding) of a token get a push from every later token with loss, even if the token itself stands in a
prompt or in tool output. So these files count prompts, responses and tool output together. Reads the public log (compact_log.py says
which), writes WORK/views/<run>_<step>.npz. Needs numpy and pyarrow, 2 GB of memory and some seconds for a step.

One entry is one token of the vocabulary:
    any, who    how many responses have it anywhere in prompt or response, and the last of them
    ctx, whoc   the same, counted only before the last token with loss of the response: only there can it have caused a push
One entry is one response:
    q, g        hash of the prompt, number of the prompt in the step       right      success or failure
    own, end    tokens with loss, place of the last one (-1: none)         size, ask  tokens of the response, of the prompt"""

import hashlib
import io
import os
import sys
from pathlib import Path

import numpy as np
from compact_log import LOGS, flat
from net2 import address, get

WORK, V = Path(os.environ.get("WORK", "work")), 151936
COLUMNS = "group_uid step score prompt_token_ids response_token_ids response_loss_mask".split()


def view(t):
    """one step of the log as a table -> the arrays of the small file"""
    (p, prompt), (a, token), (m, mask) = (flat(t, c) for c in ("prompt_token_ids", "response_token_ids", "response_loss_mask"))
    assert (np.diff(a) == np.diff(m)).all()
    n = t.num_rows
    anywhere, who, seen, last = np.zeros(V, np.int32), np.full(V, -1, np.int32), np.zeros(V, np.int32), np.full(V, -1, np.int32)
    q, own, end = [], [], []
    for i in range(n):
        ask, say, learned = prompt[p[i] : p[i + 1]], token[a[i] : a[i + 1]], np.flatnonzero(mask[m[i] : m[i + 1]])
        q.append(int.from_bytes(hashlib.blake2b(ask.tobytes(), digest_size=8).digest(), "little"))
        own.append(len(learned))
        end.append(int(learned[-1]) if len(learned) else -1)
        w = np.unique(np.concatenate([ask, say]))
        anywhere[w] += 1
        who[w] = i
        if end[-1] >= 0:  # what stands at a place is used only for the tokens behind it
            w = np.unique(np.concatenate([ask, say[: end[-1]]]))
            seen[w] += 1
            last[w] = i
    out = dict(any=anywhere, who=who, ctx=seen, whoc=last, q=np.array(q, np.uint64), own=np.array(own), end=np.array(end))
    out["g"] = np.unique(np.array(t["group_uid"].to_pylist()), return_inverse=True)[1]
    out["right"] = np.array(t["score"].to_pylist()) > 0.5
    return out | dict(size=np.diff(a), ask=np.diff(p))


if __name__ == "__main__":
    import pyarrow.parquet as pq

    run, first, last = map(int, sys.argv[1:4])
    (WORK / "views").mkdir(parents=True, exist_ok=True)
    for step in range(first, last + 1):
        file = WORK / f"views/{run}_{step:03d}.npz"
        if file.exists() or (run, step) == (1, 50):
            continue
        t = pq.read_table(io.BytesIO(get(address(LOGS[run], f"data/step_{step:05d}.parquet"))), columns=COLUMNS)
        assert set(t["step"].to_pylist()) == {step}
        np.savez_compressed(file, **view(t))
        print(run, step, t.num_rows, "responses", flush=True)
