"""What the responses of Repair-32B say about their own success, taken out of the public log. No reward is read.

    WORK=<folder> python texts32.py              one pass over the archive (45.4 GB; it stops at the first file of the trainer)
    WORK=<folder> python texts32.py <file>       from a copy of the archive on the disk

Writes WORK/judge/txt/<block>.json.gz (512 running numbers each). For every response:
    task, done, eval, total, mtime     name of the task, completed or cut off, time of the tests, time in all, when the file was written
    ed                                 its edits: command, path, old text, new text, line, did the tool confirm it
    runs, nruns, nsh                   its own runs of scripts and tests, table of look() for the last twelve; how many; commands that may write files
    kinds, turns, think, final, last, why    calls of each kind, turns, length of the thoughts, last words
Files that the response made itself (scripts that show the bug) are kept by name only. Needs pyarrow, 1 GB of memory, ten minutes."""

import gzip
import json
import os
import re
import sys
import tarfile
import time
from pathlib import Path

from judge_files import H

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "repair32"))  # for flow.py

OUT = H + "txt/"
NAME = re.compile(r"-swe-(.+?)-([0-9a-f]{8})-(\d{12})-R(\d+)\.txt$")
CALL = re.compile(r"<function=(\w+)>(.*?)(?:</function>|\Z)", re.S)
PAR = re.compile(r"<parameter=(\w+)>(.*?)</parameter>", re.S)
SPLIT = re.compile(r"^\[(TRAIN|-----)\] ", re.M)
WRITE = re.compile(
    r"sed -i|git (apply|checkout|stash|reset|revert|restore|cherry-pick|merge)|\bpatch |>\s*/?testbed|>>|open\([^)]*['\"][wa]|"
    r"\bmv\b|\bcp\b|\brm\b|tee |\bpip3? install|setup\.py|cat\s*<<|cat\s*>|echo .*>"
)
RS = b"RESPONSE (per-token mask visualization):\n"
P0 = b"RAW TOKEN IDS (prompt only):\n" + b"=" * 80
TIME = re.compile(rb'"eval_time_ms": *([-\d.]+), *"total_time_ms": *([-\d.]+)')
PASS, FAIL, ERR = re.compile(r"(\d+) passed"), re.compile(r"(\d+) failed"), re.compile(r"(\d+) errors?\b")
RAN = re.compile(r"Ran (\d+) tests?")
UF = re.compile(r"FAILED \(([^)]*)\)")
EXC = re.compile(r"^(\w*(?:Error|Exception|Warning))\b", re.M)
SCRATCH = re.compile(r"repro|test|debug|check|demo|example|verify|tmp")


def cut(s):
    s = s[1:] if s.startswith("\n") else s
    return s[:-1] if s.endswith("\n") else s


def num(rx, s):
    m = rx.findall(s)
    return int(m[-1]) if m and isinstance(m[-1], str) and m[-1].isdigit() else 0


def kind_of(cmd):
    """1 a test program, 2 another Python program, 0 anything else"""
    c = cmd.lower()
    return 1 if ("pytest" in c or "unittest" in c or "runtests" in c or "nosetest" in c) else 2 if ("python" in c) else 0


def look(cmd, out):
    """[kind of run, exit code, passed, failed, errors, traceback, 'ok'/'pass' words, 'fail' words, last exception]"""
    m = re.match(r"\s*code: *(-?\d+)", out)
    code = int(m[1]) if m else -9
    low, e, u, f = out.lower(), EXC.findall(out), UF.findall(out), num(FAIL, out)
    if u:
        f = max(f, sum(int(x) for x in re.findall(r"=(\d+)", u[-1])))
    passed = num(PASS, out) or (num(RAN, out) - f if RAN.search(out) else 0)
    good = low.count("passed") + low.count("success") + low.count(" ok")
    trace = int("Traceback (most recent" in out)
    return [kind_of(cmd), code, passed, f, num(ERR, out), trace, good, low.count("fail") + low.count("error"), e[-1] if e else ""]


def one(x):
    """the file of one response -> its row"""
    r, k, h = x.find(RS), x.rfind(P0), x[:1200]
    p = SPLIT.split(x[r + len(RS) + 81 : k].decode("utf8", "replace"))  # TRAIN = written by the model, ----- = by the tools
    ed, sh, runs, last, kinds, turns, think, final, lastthink = [], [], [], [], {}, 0, 0, "", ""
    for i in range(1, len(p) - 1, 2):
        if p[i] != "TRAIN":
            continue
        turns += 1
        lastthink, _, final = p[i + 1].rpartition("</think>")
        think += len(lastthink)
        c = CALL.search(final)
        out = p[i + 3] if i + 3 < len(p) and p[i + 2] != "TRAIN" else ""
        if not c:
            kinds["none"] = kinds.get("none", 0) + 1
            continue
        a, f = {u: cut(v) for u, v in PAR.findall(c[2])}, c[1]
        if f in ("file_editor", "str_replace_editor"):
            w = a.get("command", "")
            kinds[w[:12]] = kinds.get(w[:12], 0) + 1
            if w in ("str_replace", "create", "insert", "undo_edit"):
                ok = int(any(z in out[:700] for z in ("has been edited", "File created at", "created successfully", "undone")))
                path = a.get("path", "")
                if w == "create":
                    old, new = "", "" if SCRATCH.search(path.lower()) else a.get("file_text", "")[:3000]
                else:
                    old, new = a.get("old_str", ""), a.get("new_str", "")
                ed.append([w, path, old, new, a.get("insert_line", ""), ok])
        elif f == "execute_bash":
            s = a.get("cmd", a.get("command", ""))
            kinds["bash"] = kinds.get("bash", 0) + 1
            runs.append(look(s, out))
            last.append([s[:160], out[-260:]])
            if WRITE.search(s):
                sh.append(s[:200])
        else:
            kinds[f[:12]] = kinds.get(f[:12], 0) + 1
    m = TIME.search(h)
    row = dict(done=int(b"Status: COMPLETED" in h), eval=float(m[1]) if m else -1.0, total=float(m[2]) if m else -1.0, ed=ed, sh=sh[:6])
    row |= dict(nsh=len(sh), runs=runs[-12:], nruns=len(runs), last=last[-2:], kinds=kinds, turns=turns, think=think)
    return row | dict(final=final[-300:], why=lastthink[-450:])


if __name__ == "__main__":
    from flow import archive

    os.makedirs(OUT, exist_ok=True)
    have = {int(f[:3]) for f in os.listdir(OUT) if f.endswith(".json.gz")}
    opened, age, n, say, t0 = {}, {}, 0, 0, time.time()

    def write(b):
        with gzip.open(OUT + "tmp.gz", "wt", compresslevel=6) as f:
            json.dump(opened.pop(b), f)
        os.replace(OUT + "tmp.gz", OUT + f"{b:03d}.json.gz")

    tar = tarfile.open(fileobj=archive(sys.argv[1] if len(sys.argv) > 1 else None)[1], mode="r|", bufsize=1 << 22)
    for member in tar:
        if "train_data/" in member.name or "rollout_data/" in member.name:
            break  # from here on the files of the trainer
        m = NAME.search(member.name)
        if not member.isfile() or not m:
            continue
        n += 1
        k = int(m[4])
        b = k // 512
        if b not in have:
            opened.setdefault(b, {})[k] = one(tar.extractfile(member).read()) | dict(task=m[1] + "-" + m[2], mtime=int(member.mtime))
            age[b] = n
            for q in [q for q in opened if n - age[q] > 1500]:
                write(q)
        tar.members = []
        if time.time() - say > 60:
            say = time.time()
            print(f"{say - t0:.0f} s, {n} responses, open {sorted(opened)}", flush=True)
    for q in list(opened):
        write(q)
    print(f"finished {time.time() - t0:.0f} s, {n} responses", flush=True)
