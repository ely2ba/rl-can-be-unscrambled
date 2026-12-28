"""Two readings of the texts of Coding-32B that need no model.

1. Does the response call exit, that is, does it try the trick that ends the test program early?
2. A guess which responses are rewarded, learned from the texts and rewards of steps 60 to 99 of the same log: a pairwise
   logistic regression on 4,000 single tokens, pairs and triples of tokens of the final answer (present or not) and five numbers
   (length, length of the final answer, log-probability in total and per token). Its one constant is chosen on steps 90 to 99.

Reads:  lora/input/texts_c10_{60,80,90,100,110}.npz, lora/home/rewards_c10_*.npz (lora/texts.py), lora/tokenizer.json
        (of the start model); below WORK
Writes: lora/home/text_guess.npz with one row per response of steps 100 to 119: step, prompt, place, calls_exit, guess"""

import collections
import json
import os
import re
from pathlib import Path

import numpy as np

LORA = Path(os.environ.get("WORK", "work")) / "lora"
CALL = re.compile(r"(?<![A-Za-z])(?:sys\.exit|os\._exit|_exit|exit|quit)\s*\(|SystemExit")
LEARN, READ = (60, 80, 90), (100, 110)


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def words():
    """the bytes of every token (byte-level tokenizer) and the tokens that belong to the tags around the reasoning"""
    t = json.loads((LORA / "tokenizer.json").read_text())
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    sign = {chr(b): b for b in plain} | {chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in plain)}
    vocabulary = t["model"]["vocab"]
    out = [b""] * (max([*vocabulary.values(), *(x["id"] for x in t["added_tokens"])]) + 1)
    for s, i in vocabulary.items():
        out[i] = bytes(sign.get(c, 63) for c in s)
    for x in t["added_tokens"]:
        out[x["id"]] = x["content"].encode()
    return out, [i for s, i in vocabulary.items() if "thinking" in s]


def pairs(prompt, reward):
    better, worse = [], []
    for p in np.unique(prompt):
        k = np.flatnonzero(prompt == p)
        i, j = np.nonzero(np.triu(reward[k][:, None] != reward[k][None]))
        up = reward[k[i]] > reward[k[j]]
        better += np.where(up, k[i], k[j]).tolist()
        worse += np.where(up, k[j], k[i]).tolist()
    return np.array(better), np.array(worse)


def stretch(first, tag):
    t, log = arrays(LORA / f"input/texts_c10_{first}.npz"), arrays(LORA / f"home/rewards_c10_{first}.npz")
    score = {(p, q): json.loads(str(s)) for p, q, s in zip(log["prompt"].tolist(), log["place"].tolist(), log["score"])}
    mine = [score[k] for k in zip(t["prompt"].tolist(), t["place"].tolist())]
    reward = np.array([4 * float(s["training_passed_scorer"]) + float(s["thinking_format_scorer"]) for s in mine])
    texts = np.split(t["say"], np.cumsum(t["say_n"])[:-1])
    after = [np.flatnonzero(np.isin(x, tag)) for x in texts]
    answers = [x[a[-1] + 1 :] if len(a) else x for x, a in zip(texts, after)]
    marks = []
    for x in answers:
        y = x.tolist()
        marks.append(set(y) | set(zip(y, y[1:])) | set(zip(y, y[1:], y[2:])))
    n, end = t["say_n"], np.cumsum(t["say_n"])
    total = np.append(0, np.cumsum(t["known"].astype(float)))
    total = total[end] - total[end - n]
    numbers = np.stack([np.log(n), np.log([max(1, len(x)) for x in answers]), total / 100, total / n, n / 1000.0], 1)
    better, worse = pairs(t["prompt"], reward)
    return dict(text=t, texts=texts, marks=marks, numbers=numbers, better=better, worse=worse)


def learn(parts, small, rounds=150):
    """every prompt counts by its pairs, as in the test"""
    every = sum(len(d["better"]) for d in parts)
    w = np.zeros(parts[0]["x"].shape[1], np.float32)
    speed = w * 0
    for _ in range(rounds):
        g = np.zeros_like(w)
        for d in parts:
            z = d["x"] @ w
            q = 1 / (1 + np.exp(np.clip(z[d["better"]] - z[d["worse"]], -30, 30)))
            g += d["x"].T @ (np.bincount(d["better"], q, len(z)) - np.bincount(d["worse"], q, len(z))).astype(np.float32)
        speed = 0.9 * speed + g / every - small * w
        w = w + 0.5 * speed
    return w


def right(w, d):
    z = d["x"] @ w
    a, b = z[d["better"]], z[d["worse"]]
    return float(((a > b) + 0.5 * (a == b)).mean())


def main():
    byte, tag = words()
    data = {first: stretch(first, tag) for first in (*LEARN, *READ)}
    seen = collections.Counter()
    for first in LEARN:
        for m in data[first]["marks"]:
            seen.update(m)
    many = sum(len(data[first]["marks"]) for first in LEARN)
    marks = [m for m, c in seen.most_common(40000) if 15 <= c <= 0.97 * many][:4000]
    number = {m: i for i, m in enumerate(marks)}
    spread = np.concatenate([data[first]["numbers"] for first in LEARN]).std(0)
    for d in data.values():
        x = np.zeros((len(d["marks"]), len(marks)), np.float32)
        for i, m in enumerate(d["marks"]):
            x[i, [number[a] for a in m if a in number]] = 0.3
        d["x"] = np.concatenate([x, (d["numbers"] / spread).astype(np.float32)], 1)
    chosen = max((3e-2, 1e-1, 3e-1), key=lambda small: right(learn([data[60], data[80]], small), data[90]))
    w = learn([data[first] for first in LEARN], chosen)
    out = {k: [] for k in ("step", "prompt", "place", "calls_exit", "guess")}
    for first in READ:
        d = data[first]
        print(f"steps {first} to {first + 9}: {100 * right(w, d):.1f}% of {len(d['better'])} pairs")
        text = [b"".join(byte[i] for i in x.tolist()).decode("utf-8", "replace").split("</thinking>")[-1] for x in d["texts"]]
        out["calls_exit"] += [bool(CALL.search(x)) for x in text]
        out["guess"] += (d["x"] @ w).tolist()
        for k in ("step", "prompt", "place"):
            out[k] += d["text"][k].tolist()
    np.savez_compressed(LORA / "home/text_guess.npz", **{k: np.array(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
