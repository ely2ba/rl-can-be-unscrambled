"""What stood in every single text of a step? The words of every tool output, of every prompt and of every response's own part.

    WORK=<folder> python library.py keep                  WORK/library/keep.npy: the words that are rare enough to be useful
    WORK=<folder> python library.py first 1-49 51-200     WORK/library/first_<step>.npz and .json.gz
    WORK=<folder> python library.py second 1-130

Reads the public logs (columns only), WORK/tokenizer.json (tokenizer.json of the start model) and, for keep, WORK/held of steps 1 to
100 of the first run (held_words.py). Needs numpy, pyarrow, tokenizers, 2 GB of memory and a minute for a step.

keep    a word is kept if in some window of twenty steps at most one step of the first run had it in view of a trained response
npz     one entry per tool output: resp = its response, key = number of the call before it (text in the .json.gz), a, b = its
        places in the response, at = where its words begin in tok (distinct kept words)
        one entry per response: end = last trained place (-1: none), trained, right = success, g = prompt, own = generated tokens with loss,
        size = tokens; own_at, own_tok and ask_at, ask_tok = distinct kept words of its own part and of its prompt
json.gz the calls: "view | path | lines" for the editor, "tool | command" for others. The commands stand in the public logs; this file
        is not part of the repository"""

import gzip
import json
import re
import sys

import numpy as np

from public import WORK, V, flat, step_of_log, steps, trained

CALL = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)
COLUMNS = ["group_uid", "step", "score", "prompt_token_ids", "response_token_ids", "response_loss_mask"]


def key_of(text):
    """a tool call in short"""
    c = CALL.search(text)
    if not c:
        return "no call"
    try:
        j = json.loads(c[1])
        a = j.get("arguments", {})
        a = json.loads(a) if isinstance(a, str) else a
        if j.get("name") == "str_replace_editor":
            return f"{a.get('command')} | {a.get('path')} | {a.get('view_range') or ''}"
        return f"{j.get('name')} | {str(a.get('command', a))[:400]}"
    except Exception:
        return "unread | " + re.sub(r"\s+", " ", c[1])[:400]


def keep_words():
    view, kept = np.zeros((101, V), bool), np.zeros(V, bool)
    for s in range(1, 101):
        if s != 50:
            view[s] = np.unpackbits(np.load(WORK / f"held/first_{s:03d}.npz")["heldT"])[:V]
    for j in range(9):
        kept |= view[10 * j + 1 : 10 * j + 21].sum(0) <= 1
    (WORK / "library").mkdir(parents=True, exist_ok=True)
    np.save(WORK / "library/keep.npy", kept)
    print(int(kept.sum()), "words kept")


def one_step(run, s, t, keep, decode):
    """t: the log of the step as a table -> arrays, texts of the calls"""
    assert set(t["step"].to_pylist()) == {s}
    group = np.unique(np.array(t["group_uid"].to_pylist()), return_inverse=True)[1]
    right = np.array(t["score"].to_pylist()) > 0.5
    (P, p), (A, a), (M, m) = (flat(t, c) for c in ("prompt_token_ids", "response_token_ids", "response_loss_mask"))
    n = len(p) - 1
    assert (a == m).all()
    own = np.array([int((M[a[i] : a[i + 1]] > 0).sum()) for i in range(n)])
    end, keys = np.full(n, -1), {}
    resp, key, begin, stop, at, tok, own_at, own_tok, ask_at, ask_tok = [], [], [], [], [0], [], [0], [], [0], []

    def words(x, offsets, store):
        w = np.unique(x)
        w = w[keep[w]]
        store.append(w)
        offsets.append(offsets[-1] + len(w))

    for i in range(n):
        ask, say, on = P[p[i] : p[i + 1]], A[a[i] : a[i + 1]], M[a[i] : a[i + 1]] > 0
        if on.any():
            end[i] = int(np.flatnonzero(on)[-1])
        words(say[on], own_at, own_tok)
        words(ask, ask_at, ask_tok)
        edge = np.flatnonzero(np.diff(np.r_[0, on.astype(np.int8), 0]))  # the response's own parts; tool outputs lie between them
        starts, ends = edge[::2], edge[1::2]
        for k in range(len(starts)):
            after = int(starts[k + 1]) if k + 1 < len(starts) else len(say)
            if after - ends[k] >= 3:
                words(say[ends[k] : after], at, tok)
                resp.append(i)
                key.append(keys.setdefault(key_of(decode(say[starts[k] : ends[k]].tolist())), len(keys)))
                begin.append(int(ends[k]))
                stop.append(after)
    join = lambda x: np.concatenate(x).astype(np.int32) if x else np.zeros(0, np.int32)
    arrays = dict(
        resp=np.array(resp, np.int16),
        key=np.array(key, np.int32),
        a=np.array(begin, np.int32),
        b=np.array(stop, np.int32),
        at=np.array(at, np.int32),
        tok=join(tok),
        end=end,
        trained=trained(run, right, group, own),
        right=right,
        g=group.astype(np.int16),
        own=own,
        own_at=np.array(own_at),
        own_tok=join(own_tok),
        ask_at=np.array(ask_at),
        ask_tok=join(ask_tok),
        size=np.diff(a),
    )
    return arrays, list(keys)


def main(run, chosen):
    from tokenizers import Tokenizer

    tokenizer, keep = Tokenizer.from_file(str(WORK / "tokenizer.json")), np.load(WORK / "library/keep.npy")
    for s in chosen:
        arrays, calls = one_step(run, s, step_of_log(run, s, COLUMNS), keep, lambda x: tokenizer.decode(x, skip_special_tokens=False))
        np.savez_compressed(WORK / f"library/{run}_{s:03d}.npz", **arrays)
        with gzip.open(WORK / f"library/{run}_{s:03d}.json.gz", "wt") as f:
            json.dump(calls, f)
        print(run, s, len(arrays["g"]), "responses, tool outputs", len(arrays["resp"]), "different calls", len(calls), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "keep":
        keep_words()
    else:
        main(sys.argv[1], steps(sys.argv[1], sys.argv[2:]))
