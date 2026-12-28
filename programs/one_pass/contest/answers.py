"""Contest-27B, two sister runs: from the public logs to one file of numbers per step, and to the input of passes.py.

    WORK=work python answers.py fetch       steps 1 to 40 of both runs, 80 files, 0.7 GB, about 10 minutes
    WORK=work python answers.py curves      what the trainers logged for every step (TensorBoard files)
    WORK=work python answers.py texts       token ids of the drawn answers

Run A is mr-runs-calib-base-lr2e-5, run B mr-runs-calib2-a-lr2e-5-token-mean. Which answers are read was drawn by lot and sealed before any
pass: experiments/one_pass/sister_logs/first/key.json (steps 1 to 20) and second/key.json (steps 21 to 40). The programs that drew them are
beside the keys.
Writes, below WORK/contest:
    answers/<run>_<step>.npz     all 256 answers: n (tokens, -1 = not counted), score, group (0 to 31, eight answers each), uid, sha
                                 (SHA-1 of the text), closed (does the thinking end?), fences (code marks after it); and token ids: ask,
                                 ask_n (the 32 prompts), kept, words (answers of prompts with a success and with failures of both kinds)
    curves_<run>.json            name of the curve -> step -> value
    key.json, key_second.json    copies of the sealed keys
    texts/<run>_<first>.npz      ask, ask_n, say, say_n, asked (which prompt), number (as in the key), step
The files with token ids of public answers are for the pass only. Needs the package tokenizers."""

import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fetch import small, tree  # noqa: E402

OUT = Path(os.environ.get("WORK", "work")) / "contest"
SEALED = Path(__file__).resolve().parents[3] / "experiments/one_pass/sister_logs"
BASE = ("Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0")
RUNS = {
    "A": ("davidafrica/mr-runs-calib-base-lr2e-5", "4a26f5649976ed6c8579cbc7dc29badf79630d17"),
    "B": ("davidafrica/mr-runs-calib2-a-lr2e-5-token-mean", "ebf825ce0edcb3239caa5c1cb2c467f76a7daf34"),
}
LIMIT = 16384  # tokens; where an answer is cut off
HEAD, MID, TAIL = "system\n", "\nuser\n", "\nassistant\n<think>\n"


def whole(shown: str) -> str:
    """the prompt as the model saw it: the log drops the marks <|im_start|> and <|im_end|>"""
    if not (shown.startswith(HEAD) and shown.endswith(TAIL) and MID in shown):
        raise ValueError("another form of prompt")
    i = shown.index(MID)
    system, user = shown[len(HEAD) : i], shown[i + len(MID) : -len(TAIL)]
    return f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n"


def numbers(raw: bytes, tok) -> dict:
    """one step. Only answers to prompts with both scores are split into tokens, because it takes time"""
    rows = [json.loads(x) for x in raw.decode("utf-8").split("\n") if x.strip()]
    assert len(rows) == 256
    ids = lambda texts: [np.array(e.ids, np.int32) for e in tok.encode_batch(texts, add_special_tokens=False)]
    names = [r["uid"].rsplit("_", 2)[0] for r in rows]
    place = {x: i for i, x in enumerate(dict.fromkeys(names))}
    g, score = np.array([place[x] for x in names]), np.array([r["score"] for r in rows], np.float32)
    after = [r["output"].split("</think>")[-1] if "</think>" in r["output"] else None for r in rows]
    both = np.array([len(set(score[g == q])) > 1 for q in g])
    words = dict(zip(np.flatnonzero(both), ids([rows[i]["output"] for i in np.flatnonzero(both)])))
    n = np.array([len(words[i]) if both[i] else -1 for i in range(256)])
    asks = [rows[int(np.flatnonzero(g == q)[0])]["input"] for q in range(len(place))]
    assert all(r["input"] == asks[q] for r, q in zip(rows, g))
    prompts, near, keep = ids([whole(a) for a in asks]), n >= LIMIT - 400, np.zeros(256, bool)
    for q in range(len(place)):
        m = g == q
        keep |= m & bool((score[m] == 1).any() and ((score[m] == 0) & ~near[m]).any() and ((score[m] == 0) & near[m]).any())
    kept = np.flatnonzero(keep)
    return dict(
        n=n,
        score=score,
        group=g,
        uid=np.array([r["uid"] for r in rows]),
        sha=np.array([hashlib.sha1(r["output"].encode("utf-8", "surrogatepass")).hexdigest() for r in rows]),
        closed=np.array([a is not None for a in after]),
        fences=np.array([-1 if a is None else a.count("```") for a in after]),
        ask=np.concatenate(prompts),
        ask_n=np.array([len(p) for p in prompts]),
        kept=kept,
        words=np.concatenate([words[i] for i in kept] + [np.zeros(0, np.int32)]),
    )


def fetch() -> None:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_str(small(BASE[0], "tokenizer.json", BASE[1]).decode())
    for run, (repo, revision) in RUNS.items():
        for step in range(1, 41):
            file = OUT / f"answers/{run}_{step:02d}.npz"
            if not file.exists():
                np.savez_compressed(file, **numbers(small(repo, f"logs/rollouts/{step}.jsonl", revision), tok))
                print(time.strftime("%H:%M:%S"), file.name, flush=True)


# ---------------------------------------------------------------- the trainers' curves


def varint(b: bytes, i: int) -> tuple[int, int]:
    n = s = 0
    while True:
        n, s, i, more = n | (b[i] & 127) << s, s + 7, i + 1, b[i] >= 128
        if not more:
            return n, i


def fields(b: bytes):
    """(number, kind, value) of the fields of one protocol-buffer message"""
    i = 0
    while i < len(b):
        k, i = varint(b, i)
        if k & 7 == 0:
            v, i = varint(b, i)
        else:
            size, i = {1: (8, i), 5: (4, i)}.get(k & 7) or varint(b, i)
            v, i = b[i : i + size], i + size
        yield k >> 3, k & 7, v


def curves_of(raw: bytes) -> dict[str, dict[int, float]]:
    """a TensorBoard file without its library: single numbers per step"""
    at, out = 0, {}
    while at + 12 <= len(raw):
        n = struct.unpack("<Q", raw[at : at + 8])[0]
        event, at, step = list(fields(raw[at + 12 : at + 12 + n])), at + 16 + n, 0
        for number, kind, value in event:
            if number == 2 and kind == 0:
                step = value
            for _, _, one in fields(value) if number == 5 else ():
                parts = {f: (w, v) for f, w, v in fields(one)}
                name, x = parts[1][1].decode(), parts[2][1] if parts.get(2, (0,))[0] == 5 else None
                for f, w, v in fields(parts[8][1]) if 8 in parts else ():
                    if f == 5 and len(v) == 4:
                        x = v
                if x is not None:
                    out.setdefault(name, {})[step] = struct.unpack("<f", x)[0]
    return out


def curves() -> None:
    for run, (repo, revision) in RUNS.items():
        out = {}
        files = sorted(x["path"] for x in tree(f"models/{repo}", "logs/tb", revision))
        for path in files:  # a later file replaces the steps of an earlier one
            for name, values in curves_of(small(repo, path, revision)).items():
                out.setdefault(name, {}).update(values)
        (OUT / f"curves_{run}.json").write_text(json.dumps(out))


# ---------------------------------------------------------------- the drawn answers


def texts() -> None:
    for name, folder in (("key", "first"), ("key_second", "second")):
        (OUT / f"{name}.json").write_bytes((SEALED / folder / "key.json").read_bytes())
        key, files = json.loads((OUT / f"{name}.json").read_text()), {}
        for number, x in key.items():
            files.setdefault((x["run"], x["first"]), []).append((int(number), x))
        for (run, first), rows in files.items():
            asks, says, asked, at = [], [], [], {}
            for _, x in rows:
                with np.load(OUT / f"answers/{run}_{x['step']:02d}.npz", allow_pickle=False) as z:
                    z = {k: z[k] for k in z.files}
                (j,) = [j for j, (u, s) in enumerate(zip(z["uid"], z["sha"])) if u.endswith("_" + x["place"]) and s == x["sha"]]
                q = int(z["group"][j])
                if (x["step"], q) not in at:
                    at[x["step"], q] = len(asks)
                    asks.append(np.split(z["ask"], np.cumsum(z["ask_n"])[:-1])[q])
                asked.append(at[x["step"], q])
                says.append(np.split(z["words"], np.cumsum(z["n"][z["kept"]])[:-1])[int(np.flatnonzero(z["kept"] == j)[0])])
                assert len(says[-1]) == x["tokens"]
            size = lambda xs: np.array([len(x) for x in xs], np.int32)
            out = dict(ask=np.concatenate(asks), ask_n=size(asks), say=np.concatenate(says), say_n=size(says), asked=np.array(asked))
            out |= dict(number=np.array([n for n, _ in rows], np.int32), step=np.array([x["step"] for _, x in rows], np.int32))
            np.savez_compressed(OUT / f"texts/{run}_{first}.npz", **out)
            print(f"{run}_{first}: {len(rows)} answers, {len(out['say'])} tokens", flush=True)


if __name__ == "__main__":
    for folder in ("answers", "texts"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    for what in sys.argv[1:] or ("fetch", "curves", "texts"):
        dict(fetch=fetch, curves=curves, texts=texts)[what]()
