"""First of all programs for Contest-27B: fetches the lists of files, the trainer's curves, the tokenizer and the last normalization of the
start model, and lays the small tables of this folder where the others look for them.

    python start.py        the 13 runs of Table 14; some minutes, 50 MB of traffic
    python start.py all    all 48 runs, which programs/distance/contest27b needs

reads   davidafrica/mr-runs-<name>, Qwen/Qwen3.8-27B on Hugging Face, at the revisions in runs/runs.json
writes  WORK/contest/queue.txt, dl/trees.json, dl/qwen/ (tokenizer, norm_3.8.npy); WORK/logs/contest/curves.json and copies of dim.npy,
        tasks.json, words.json, patterns.json"""

import re
import shutil
import struct
import urllib.request

from lab import *

# run: first and last step (the runs whose logged score is the trained reward); base-s1 first, because the others are compared with it
RUNS = {"rl32n-base-s1": (1, 90), "rl32n-sft-pro-s2": (1, 90), "rl32n-opd-pro-s1": (1, 72), "rl32n-opd-anti-s2": (1, 70)}
RUNS |= {
    f"rl32n-{x}": (1, 25)
    for x in "base-s2 base-s3 opd-anti-s1 opd-anti-s3 opd-pro-s2 sft-anti-s1 sft-anti-s2 sft-anti-s3 sft-pro-s1".split()
}
if sys.argv[1:] == ["all"]:
    names = [(f"rl75c-{arm}-s{seed}", 60) for arm in ("base", "opd-anti", "sft-anti") for seed in (1, 2, 3)]
    names += [(f"rl32-{arm}-s{seed}", 25) for arm in ("base", "opd-anti", "sft-anti") for seed in (1, 2, 3)]
    names += [(f"rl32-{arm}-s{seed}", 25) for arm in ("opd-pro", "sft-pro") for seed in (1, 2)]
    names += [(f"rl32f-{x}", 25) for x in ("opd-anti-s2", "opd-pro-s1", "sft-anti-s3", "sft-pro-s2")]
    names += [(f"rl-{arm}-s1", 60) for arm in ("opd-anti", "opd-pro", "sft-anti", "sft-pro")]
    names += [(f"rl-{arm}-s2", 25) for arm in ("base", "opd-anti", "opd-pro", "sft-anti", "sft-pro")]
    RUNS |= {name: (1, last) for name, last in names}


def files(run):
    """[path, bytes] of every file of the repository"""
    out, url = [], f"{HUB}api/models/{repo(run)}/tree/{revision(repo(run))}?recursive=true&limit=1000"
    while url:
        for go in range(6):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-client"}), timeout=60) as r:
                    out += json.loads(r.read())
                    link = r.headers.get("Link") or ""
                break
            except OSError as e:
                print("wait", e, flush=True)
                time.sleep(5 * 2**go)
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return [[x["path"], x.get("size", 0)] for x in out if x["type"] == "file"]


def varint(b, i):
    n = s = 0
    while True:
        c = b[i]
        i += 1
        n |= (c & 127) << s
        s += 7
        if c < 128:
            return n, i


def fields(b):
    """the fields of one protobuf message: number, kind, value"""
    i = 0
    while i < len(b):
        k, i = varint(b, i)
        f, w = k >> 3, k & 7
        if w == 0:
            v, i = varint(b, i)
        elif w == 1:
            v = b[i : i + 8]
            i += 8
        elif w == 5:
            v = b[i : i + 4]
            i += 4
        else:
            n, i = varint(b, i)
            v = b[i : i + n]
            i += n
        yield f, w, v


def curves(raw):
    """a TensorBoard file without tensorflow -> {name: {step: value}}"""
    at, out = 0, {}
    while at + 12 <= len(raw):
        n = struct.unpack("<Q", raw[at : at + 8])[0]
        data = raw[at + 12 : at + 12 + n]
        at += 16 + n
        if len(data) < n:
            break
        step = 0
        for f, w, v in fields(data):
            if f == 2 and w == 0:
                step = v
            for f2, _, v2 in fields(v) if f == 5 else ():
                name = value = None
                for f3, w3, v3 in fields(v2) if f2 == 1 else ():
                    if f3 == 1:
                        name = v3.decode()
                    if f3 == 2 and w3 == 5:
                        value = struct.unpack("<f", v3)[0]
                    for f4, w4, v4 in fields(v3) if f3 == 8 else ():
                        if f4 == 5 and len(v4) == 4:
                            value = struct.unpack("<f", v4)[0]
                if name is not None and value is not None:
                    out.setdefault(name, {})[step] = value
    return out


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    for d in (M + "dl/qwen", M + "dl/head", M + "dl/b", M + "dl/reward", M + "dl/apollo", M + "out", M + "lock", LAB):
        os.makedirs(d, exist_ok=True)
    for name in ("dim.npy", "tasks.json", "words.json", "patterns.json"):
        shutil.copy(here / name, LAB + name)
    open(M + "queue.txt", "w").write("".join(f"{run} {a} {b}\n" for run, (a, b) in RUNS.items()))
    trees = {run: files(run) for run in RUNS}
    json.dump(trees, open(M + "dl/trees.json", "w"))
    sizes = {}
    for run, listed in trees.items():
        found = {}
        for path in sorted(p for p, _ in listed if "/tb/" in p):
            for name, values in curves(get(f"{HUB}{repo(run)}/resolve/{revision(repo(run))}/{path}")).items():
                found.setdefault(name, {}).update(values)
        sizes[run] = {"actor/grad_norm": found["actor/grad_norm"]}
        print(run, len(found), "curves", flush=True)
    json.dump(sizes, open(LAB + "curves.json", "w"))
    q = "Qwen/Qwen3.8-27B"
    open(M + "dl/qwen/Qwen3.8-27B.tokenizer.json", "wb").write(get(f"{HUB}{q}/resolve/{revision(q)}/tokenizer.json"))
    where = json.loads(get(f"{HUB}{q}/resolve/{revision(q)}/model.safetensors.index.json"))["weight_map"]
    norm = next(k for k in where if k.endswith("language_model.norm.weight"))
    np.save(M + "dl/qwen/norm_3.8.npy", File(q, where[norm]).bits(norm))
