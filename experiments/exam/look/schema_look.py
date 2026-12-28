"""The one look at the exam log before the seal: names of the keys, their types and how they are nested, out of the first row of one transcript file. No value is printed or kept.
Printed besides: yes/no answers about the format, and words of a fixed list of usual role names if they occur under the usual keys."""
import json, sys, time, urllib.request, zlib
URL = "https://huggingface.co/redthag/gpt-oss-120b-control-oss430-v2-s4/resolve/cdef85806bb7f7819c3775a4d38aed893447b51c/training/transcripts/train_iteration_000175.jsonl.gz"
BYTES = 65536
USUAL = {"assistant", "user", "system", "developer", "tool", "function", "functions.bash", "bash", "analysis", "commentary", "final", "text", "thinking", "reasoning", "tool_call", "tool_calls",
         "tool_result", "environment", "observation", "action", "train", "test"}
NAMED = {"role", "type", "name", "channel", "recipient", "kind", "split", "source"}
MARKS = ("<|start|>", "<|channel|>", "<|message|>", "<|end|>", "<|call|>", "<|return|>", "<|im_start|>")
seen = {}


def walk(x, path):
    kind = type(x).__name__
    note = seen.setdefault(path, dict(types=set(), marks=set(), words=set(), same=set()))
    note["types"].add(kind)
    if isinstance(x, str):
        note["marks"] |= {m for m in MARKS if m in x}
        if path.split(".")[-1].strip("[]") in NAMED:
            note["words"].add(x if x in USUAL else "(another word)")
    elif isinstance(x, dict):
        size = {k: len(v) for k, v in x.items() if isinstance(v, (list, str)) and len(v) > 3}
        for k, v in x.items():
            walk(v, path + "." + k)
            if k in size and isinstance(v, list):
                seen[path + "." + k]["same"] |= {j for j in size if j != k and size[j] == size[k] and isinstance(x[j], list)}
    elif isinstance(x, list):
        for v in x[:50]:
            walk(v, path + "[]")


try:
    r = urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "python-client", "Range": "bytes=0-%d" % (BYTES - 1)}), timeout=60)
    raw = zlib.decompressobj(31).decompress(r.read())
    end = raw.find(b"\n")
    print(time.strftime("%H:%M:%S", time.gmtime()), "status", r.status, "| a whole first row in these bytes:", end > 0)
    row = json.loads(raw[:end])
    del raw
    walk(row, "row")
    del row
    for p, n in seen.items():
        print(p, "|", "/".join(sorted(n["types"])), "| marks " + " ".join(sorted(n["marks"])) if n["marks"] else "", "| words " + ", ".join(sorted(n["words"])) if n["words"] else "",
              "| as long as " + ", ".join(sorted(n["same"])) if n["same"] else "")
except Exception as e:
    print("stopped:", type(e).__name__)
