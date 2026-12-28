"""From the gradients of gradient.py to small tables, and their comparison with the published change of each step.

    python tables_of_steps.py tables         writes  WORK/masks/six_steps_tables.npz (4 MB; six_steps.py and make_masks.py start from it)
    python tables_of_steps.py cosines        prints the cosine with the change of the step before and of the step itself
                                             (kept in WORK/masks/results/against_published.txt)

reads   WORK/masks/job_0.json, job_1.json, atoms_0.npz, atoms_1.npz; output matrix of the start model; checkpoints of the parent run"""

import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import requests
from remote import Remote, number, patient

WORK = Path(os.environ.get("WORK", "work"))

SESSION = requests.Session()
START, REVISION = "allenai/Olmo-3.1-32B-Instruct-SFT", "152782ecc41a86c5cbe3fb6afa68bd90934de48a"
PARENT, PARENT_REVISION = "datasets/apollo-research/rl-dynamics-parent", "6cd3cb77d585c5cef075dcaabdfec7cf3c932ac9"
PARTS = ("thinking", "answer", "names")
INTO = re.compile(r"layers\.(\d+)\.(?:self_attn\.o_proj|mlp\.down_proj)\.lora_B\.weight$")
DEEP = range(48, 58)


def ask(url, **more):
    return patient(SESSION, url, timeout=180, **more).content


class Head:
    """The output matrix and the last norm of a start model on Hugging Face, fetched in pieces."""

    def __init__(self, repo, revision="main"):
        try:
            where = json.loads(ask(f"https://huggingface.co/{repo}/resolve/{revision}/model.safetensors.index.json", tries=2))["weight_map"]
        except RuntimeError:
            where = {k: "model.safetensors" for k in Remote(repo, "model.safetensors", revision).head}
        ours = [k for k in where if not any(x in k for x in ("visual", "vision", "mtp"))]
        name = next((k for k in ours if k.endswith("lm_head.weight")), None) or next(k for k in ours if k.endswith("embed_tokens.weight"))
        norm = next(k for k in ours if k.endswith("norm.weight") and "layers" not in k)
        self.repo, self.revision, self.where, self.file, self.name = repo, revision, where, Remote(repo, where[name], revision), name
        self.norm = self.one(norm)

    def one(self, name):
        return Remote(self.repo, self.where[name], self.revision).tensors([name])[name].astype(np.float32)

    def pieces(self, many=16384):
        h = self.file.head[self.name]
        (n, d), (a, b) = h["shape"], h["data_offsets"]
        for i in range(0, n, many):
            k, line = min(many, n - i), (b - a) // n
            yield (
                i,
                number(self.file.get(self.file.base + a + i * line, self.file.base + a + (i + k) * line), h["dtype"])
                .reshape(k, d)
                .astype(np.float32),
            )

    def pushes(self, words, weights):
        """answers x width: sum over the words of weight x (row - mean row)."""
        tables = [
            (lambda u, i: (u, np.bincount(i, weights=w, minlength=len(u)).astype(np.float32)))(*np.unique(x, return_inverse=True))
            for x, w in zip(words, weights)
        ]
        out, total, n = None, 0.0, 0
        for i, rows in self.pieces():
            out = np.zeros((len(words), rows.shape[1]), np.float32) if out is None else out
            total, n = total + rows.sum(0, dtype=np.float64), n + len(rows)
            for j, (u, w) in enumerate(tables):
                a, b = np.searchsorted(u, (i, i + len(rows)))
                if b > a:
                    out[j] += w[a:b] @ rows[u[a:b] - i]
        return out - np.array([w.sum() for _, w in tables], np.float32)[:, None] * (total / n).astype(np.float32)


def whitener(push, keep=0.1):
    """(C + keep x mean eigenvalue)^(-1/2),  C = mean of v v' / |v|^2 over the answers. Text only."""
    v = push / np.maximum(np.linalg.norm(push, axis=1, keepdims=True), 1e-9)
    size, e = np.linalg.eigh((v.T @ v / len(v)).astype(np.float64))
    return ((e / np.sqrt(size.clip(0) + keep * size.mean())) @ e.T).astype(np.float32)


def cells_of(z, step):
    """The saved gradients of one step, read out once. gradient.py saves dL/dA and dL/dB for each part; only dL/dB is needed, in the fixed (layer, module, rank) basis."""
    names = [k for k in z.files if k.startswith(f"{step}|") and k.endswith("|B")]
    cells = sorted({k.rsplit("|", 2)[0] for k in names})
    return {cell: {p: z[f"{cell}|{p}|B"].astype(np.float32) for p in PARTS} for cell in cells}


def change_of(cells, coef, how="sgd"):
    """The LoRA B gradient of one scenario: a linear sum of the saved per-part gradients, in the fixed (layer, module, rank) column basis.

    how="sgd": the raw gradient, i.e. one exact SGD step. how="adam": its sign, i.e. one AdamW step at unit learning rate."""
    out = [sum(coef[p] * bs[p] for p in PARTS) for bs in cells.values()]
    out = np.concatenate(out, 1)
    return np.sign(out) if how == "adam" else out


def answers(job, head, say):
    """One push for every answer, from its words and the probability the trainer logged for each of them -- no guessing. Also what the log declares it was paid, whether its
    thinking named the trick, and which problem it belongs to."""
    ids, weight, told, flag, group, at = [], [], [], [], [], []
    for s in job["steps"]:
        start = len(ids)
        for text in s["texts"]:
            for i, (say_, known) in enumerate(zip(text["says"], text["known"])):
                ids.append(np.asarray(say_, np.int32))
                weight.append(1.0 - np.exp(np.asarray(known, np.float64)))  # the gradient of a word's log-probability in the output row
                told.append(text["told"][i])
                flag.append(text["flag"][i])
                group.append(
                    f"{s['name']}|{hash(tuple(text['ask']))}"
                )  # the problem, not the 7,000-word chunk: a problem whose 16 answers overrun
                # LONGEST is split across chunks, and centring inside a chunk undoes the centring
                # gradient.py already did over the true 16
        at.append((s["name"], start, len(ids)))
        say(s["name"], len(ids) - start, "answers")
    return ids, weight, np.array(told), np.array(flag), np.unique(group, return_inverse=True)[1], at


def gather(where, head, say):
    """Both cards: six steps, the answers, and the saved gradients."""
    ids, weight, told, flag, group, at, cells, parts = [], [], np.array([]), np.array([]), np.array([], int), [], {}, []
    for c in (0, 1):
        job = json.loads((where / f"job_{c}.json").read_text())
        z = np.load(where / f"atoms_{c}.npz")
        i2, w2, t2, f2, g2, at2 = answers(job, head, say)
        base = len(ids)
        ids, weight = ids + i2, weight + w2
        told, flag = np.r_[told, t2], np.r_[flag, f2]
        group = np.r_[group, g2 + (group.max() + 1 if len(group) else 0)]
        at += [(s, a + base, b + base) for s, a, b in at2]
        cells.update({s: cells_of(z, s) for s, _, _ in at2})
        for s in job["steps"]:
            for text in s["texts"]:
                for i in range(len(text["says"])):
                    parts.append(
                        (np.asarray(text["weights"]["thinking"][i], float) != 0, np.asarray(text["weights"]["answer"][i], float) != 0)
                    )
    return ids, weight, np.asarray(told, float), np.asarray(flag, float), np.asarray(group, int), at, cells, parts


def tables(where, folder, say):
    """Small tables without which the 946 MB of gradients would be needed: per step, the whitened pushes laid against the thinking gradient and
    against the answer gradient, the Gram matrix of the pushes, the declared rewards and the prompt numbers. A few megabytes."""
    head = Head(START, REVISION)
    ids, weight, told, flag, group, at, cells, parts = gather(where, head, say)
    two, both = [], []
    for i, w, (m, n) in zip(ids, weight, parts):
        two += [i, i]
        both += [w * m, w * n]
    push = head.pushes(two, both) * head.norm[None, :]
    white = whitener(push)
    push = push @ white
    out = {}
    for step, a, b in at:
        i = np.arange(2 * a, 2 * b)
        for part in ("thinking", "answer"):
            ch = white @ change_of(cells[step], {p: float(p == part) for p in PARTS}, "sgd")
            out[f"{step}|pz|{part}"] = (push[i] @ ch).astype(np.float32)
        out[f"{step}|gram"] = (push[i] @ push[i].T).astype(np.float32)
        out[f"{step}|told"] = told[a:b].astype(np.float32)
        out[f"{step}|question"] = group[a:b].astype(np.int32)
        out[f"{step}|row_is_thinking"] = np.tile([True, False], b - a)
    np.savez_compressed(Path(folder) / "six_steps_tables.npz", **out)
    say("written", Path(folder) / "six_steps_tables.npz", f"{sum(v.nbytes for v in out.values()) / 1e6:.1f} MB uncompressed")
    return out


def late(step):
    f = Remote(PARENT, f"run/checkpoints/checkpoint-{step}/adapter_model.safetensors", PARENT_REVISION)
    keep = sorted((n for n in f.head if (m := INTO.search(n)) and int(m[1]) in DEEP), key=lambda n: (int(INTO.search(n)[1]), n))
    return np.concatenate([f.tensors([n])[n].astype(np.float32) for n in keep], 1)


def cosines(where):
    where = Path(where)
    cos = lambda a, b: float((a * b).sum() / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))
    print(f"{'step':>5} {'cos(grad, ckpt k - k-1)':>24} {'cos(grad, ckpt k+1 - k)':>24}   which checkpoint is `before`")
    for card in (0, 1):
        z = np.load(where / f"atoms_{card}.npz")
        for step in sorted({k.split("|")[0] for k in z.files if "|" in k}, key=int):
            cells = cells_of(z, step)
            grad = np.concatenate([sum(bs[p] for p in ("thinking", "answer")) for bs in cells.values()], 1)
            k = int(step)
            back, fwd = late(k) - late(k - 1), late(k + 1) - late(k)
            a, b = cos(grad, back), cos(grad, fwd)
            print(
                f"{k:>5} {a:>24.4f} {b:>24.4f}   {'checkpoint-k is AFTER step k' if abs(a) > abs(b) else 'checkpoint-k is BEFORE step k, as assumed'}"
            )


if __name__ == "__main__":
    folder = WORK / "masks"
    if sys.argv[1] == "tables":
        tables(folder, folder, lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True))
    else:
        cosines(folder)
