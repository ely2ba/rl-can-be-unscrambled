"""What the responses of the two Repair-30B runs say about their own success, taken out of the public logs, step by step.

    WORK=<folder> python texts30.py 1 1 200          first run
    WORK=<folder> python texts30.py 2 1 133          second run

Writes WORK/judge/txt30/<run>_<step>.json.gz, a list with one entry for every response: ed, nsh, runs, nruns, kinds, turns as in
texts32.py; issue (checksum of the text of the task, by which the tasks of the runs are matched), group, score (the reward in the log).
Needs pyarrow, 1 GB of memory, five seconds for a step (only the text columns are fetched)."""

import gzip
import json
import os
import re
import sys
import time
import zlib

import pyarrow.parquet as pq
from judge_files import H
from far import Two
from net2 import address
from texts32 import ERR, EXC, FAIL, PASS, RAN, UF, WRITE, kind_of, num

OUT = H + "txt30/"
LOGS = {
    1: "datasets/ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts",
    2: "datasets/ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts-r2e_moe_maxrl_09111923",
}
COLUMNS = ["group_uid", "score", "input", "output"]
ISSUE = re.compile(r"<issue_description>\n(.*?)\n</issue_description>\n\nCan you help", re.S)


def look(cmd, out):
    """as in texts32.py, but the counts come from the last 1,200 characters (that is where test programs sum up)"""
    h, code = out[:120], -9
    i = h.find("[exit code: ")
    if i >= 0:
        x = h[i + 12 : h.find("]", i)]
        code = int(x) if x.lstrip("-").isdigit() else -9
    q = out[-1200:]
    low = q.lower()
    p = num(PASS, q) if " passed" in q else 0
    f = num(FAIL, q) if " failed" in q else 0
    e = num(ERR, q) if " error" in q else 0
    if "Ran " in q and RAN.search(q):
        p = max(p, num(RAN, q) - f)
    if "FAILED (" in q:
        f = max([f] + [int(x) for u in UF.findall(q)[-1:] for x in re.findall(r"=(\d+)", u)])
    x = EXC.findall(q) if "Error" in q or "Exception" in q else []
    good, trace = low.count("passed") + low.count("success") + low.count(" ok"), int("Traceback (most recent" in out)
    return [kind_of(cmd), code, p, f, e, trace, good, low.count("fail") + low.count("error"), x[-1] if x else ""]


def one(t):
    """the text of one response -> its row"""
    ed, runs, kinds, own, nsh, turns, bad, at, last = [], [], {}, set(), 0, 0, 0, 0, 0
    while True:
        k = t.find("<tool_call>", at)
        z = t.find("</tool_call>", k) if k >= 0 else -1
        if z < 0:
            break
        at = z + 12
        turns += 1
        r = t.find("<tool_response>", at, at + 400)
        q = t.find("</tool_response>", r) if r >= 0 else -1
        out = t[r + 15 : q if q >= 0 else r + 4000] if r >= 0 else ""
        last = q if q > 0 else at
        try:
            j = json.loads(t[k + 11 : z].strip(), strict=False)
            a, f = j.get("arguments") or {}, j.get("name", "")
        except Exception:
            bad += 1
            continue
        if not isinstance(a, dict):
            bad += 1
            continue
        if f == "str_replace_editor":
            w = str(a.get("command", ""))
            kinds[w[:12]] = kinds.get(w[:12], 0) + 1
            if w in ("str_replace", "create", "insert", "undo_edit"):
                p, mine = str(a.get("path", "")), w == "create"
                ok = int(any(z in out[:900] for z in ("has been edited", "File created", "created successfully", "undone")))
                own |= {p} if mine and ok else set()
                keep = ok and not mine and p not in own
                old, new = (str(a.get(x) or "") if keep else "" for x in ("old_str", "new_str"))
                line = str(a.get("insert_line", "")) if keep else ""
                ed.append([w, p, old, new, line, ok if p not in own or mine else -1])  # -1: a file that the response had made itself
        elif f == "shell":
            s = str(a.get("command", ""))
            kinds["bash"] = kinds.get("bash", 0) + 1
            runs.append(look(s, out))
            nsh += bool(WRITE.search(s))
        else:
            kinds[f[:12]] = kinds.get(f[:12], 0) + 1
    return dict(ed=ed, nsh=nsh, runs=runs[-12:], nruns=len(runs), kinds=kinds, turns=turns, bad=bad, chars=len(t), tail=len(t) - last)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    run, a, b = map(int, sys.argv[1:4])
    t0 = time.time()
    for k in range(a, b + 1):
        dst = OUT + f"{run}_{k:03d}.json.gz"
        if os.path.exists(dst) or (run, k) == (1, 50):
            continue
        p, o = pq.ParquetFile(Two(address(LOGS[run], f"data/step_{k:05d}.parquet"), COLUMNS)), []
        for t in p.iter_batches(batch_size=32, columns=COLUMNS, use_threads=False):
            for g, s, i, x in zip(*(t[c].to_pylist() for c in COLUMNS)):
                m = ISSUE.search(i)
                issue = zlib.crc32(re.sub(r"\s+", " ", m[1] if m else i[-3000:]).strip().encode())
                o.append(one(x) | dict(issue=issue, group=g, score=s))
        with gzip.open(OUT + "tmp.gz", "wt", compresslevel=5) as f:
            json.dump(o, f)
        os.replace(OUT + "tmp.gz", dst)
        print(
            run,
            k,
            len(o),
            f"responses, {sum(d['bad'] for d in o)} of {sum(d['turns'] for d in o)} calls unread, {time.time() - t0:.0f} s",
            flush=True,
        )
