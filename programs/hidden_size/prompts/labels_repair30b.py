"""The repository of every prompt of the first Repair-30B run: the issue text of the prompt is looked up in the public task set
R2E-Gym-Subset. No reward is read.

    python labels_repair30b.py

Writes real_groups/labels30.npz: step, group (rank of the prompt inside the step), repo, commit, how it was found (1 exact text, 2 a part
of the text, 0 not found)."""

import sys, json, time, os, re
from common import *
from ranged import Ranged
import urllib.request, pyarrow.parquet as pq, numpy as np
from tokenizers import Tokenizer

pins = json.load(open(Path(__file__).resolve().parents[2] / "full_weights" / "full_pins.json"))
R = "datasets/ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts"
T0 = time.time()


def tree(repo):
    return json.loads(
        urllib.request.urlopen(
            urllib.request.Request(
                f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true", headers={"User-Agent": "python-client"}
            ),
            timeout=60,
        ).read()
    )


norm = lambda s: re.sub(r"\s+", " ", s).strip()
book = {}
head = {}
for name in ("R2E-Gym/R2E-Gym-Subset",):
    for x in tree(name):
        if not x["path"].endswith(".parquet"):
            continue
        f = Ranged(f"https://huggingface.co/datasets/{name}/resolve/2e8108ff942f24fcb5686badfaf7f9a8808566d5/{x['path']}")
        p = pq.ParquetFile(f)
        t = p.read(["repo_name", "commit_hash", "problem_statement"])
        for r, c, q in zip(t["repo_name"].to_pylist(), t["commit_hash"].to_pylist(), t["problem_statement"].to_pylist()):
            q = norm(q)
            book[q] = (r, c)
            head.setdefault(q[:160], set()).add((r, c))
        print(x["path"], len(book), round(time.time() - T0), "s", flush=True)
tok = Tokenizer.from_file(WORK + "repair_30b/tokenizer.json")
out = []
miss = []
for s in range(int(sys.argv[1]), int(sys.argv[2]) + 1):
    try:
        f = Ranged(f"https://huggingface.co/{R}/resolve/{pins[R]}/data/step_{s:05d}.parquet")
    except Exception as e:
        print(s, "not there", str(e)[:60], flush=True)
        continue
    t = pq.ParquetFile(f).read(["group_uid", "prompt_token_ids"])
    uid = np.array(t["group_uid"].to_pylist())
    u, first, inv = np.unique(uid, return_index=True, return_inverse=True)
    for g, i in enumerate(first):
        x = tok.decode(t["prompt_token_ids"][int(i)].as_py(), skip_special_tokens=False)
        m = re.search(r"<issue_description>\n(.*?)\n</issue_description>\n\nCan you help", x, re.S)
        q = norm(m.group(1)) if m else ""
        how = 1
        hit = book.get(q)
        if hit is None:
            q2 = re.sub(r"^\[ISSUE\]\s*|\s*\[/ISSUE\]$", "", q).strip()
            hit = book.get(q2) or book.get("[ISSUE] " + q2 + " [/ISSUE]") or book.get("[ISSUE] " + q2)
        if hit is None:
            c = {h for k in ("[ISSUE] " + q[:140], q[:140]) for a, h_ in head.items() if a.startswith(k) for h in h_} if q else set()
            how = 2 if len({r for r, _ in c}) == 1 else 0
            hit = next(iter(c)) if how else ("", "")
            if not how:
                miss.append((s, g, q[:200]))
        out.append((s, g, hit[0], hit[1], how, int((inv == g).sum())))
    if s % 20 == 0:
        print(s, len(out), "missing", len(miss), round(time.time() - T0), "s", flush=True)
a = lambda k, ty=None: np.array([o[k] for o in out], ty)
np.savez_compressed(E + "labels30.npz", step=a(0), group=a(1), repo=a(2, "<U20"), commit=a(3, "<U40"), how=a(4), size=a(5))
print("done", len(out), "missing", len(miss), miss[:3], np.unique(a(2, "<U20"), return_counts=True), round(time.time() - T0), "s")
