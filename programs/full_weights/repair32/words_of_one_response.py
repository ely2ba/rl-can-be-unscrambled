"""Words that only one trained response of an interval of Repair-32B wrote, and how far their rows of the output matrix moved
(Figure 6). An interval: the ten steps before a checkpoint; the three steps before it count, too, because Adam still delivers
a part of their push. Kept are words from prompts whose finished responses had different rewards.

Reads  WORK/repair32/blk/*.npz (walk.py), head_*.npz (heads.py), stage2.npz (stage2.py), WORK/truth32.npz (key.py)
Writes WORK/repair32/words_of_one_response.npz, one row per word and interval: save (step of the checkpoint), token, number (of
       the response), step, reward, push (sum of 1 - p), moved (along the direction of the interval, in units of the rounding
       error of the row), rounding (this error, in units of 0.000001). The direction was found without any reward (stage2.py).
About two minutes, 0.3 GB."""

import numpy as np
from common import FOLDER, SAVES, V, WORK

STEPS = [(s, s - 12, s - 9) for s in SAVES]  # checkpoint, first step that counts, first step of the interval

k = np.load(WORK / "truth32.npz", allow_pickle=False)
number, first = np.unique(k["sample"], return_index=True)
step, reward = np.zeros(204 * 512, int), np.full(204 * 512, -1)
rows = {s: i for i, s in enumerate(k["raw_steps"].tolist())}
step[number] = k["step"][first]
reward[number] = np.concatenate([k["raw"][rows[s]] for s in np.unique(k["step"])])
reward[number[k["truncated"][first] > 0]] = -1  # cut off: never trained on

users, owner = np.zeros((18, V), np.int32), np.full((18, V), -1, np.int32)
push = np.zeros((18, V), np.float32)
for file in sorted((FOLDER / "blk").glob("*_*.npz")):
    p = dict(np.load(file, allow_pickle=False))
    for j, x in enumerate(p["num"]):
        if reward[x] < 0:
            continue
        a, b = p["own_off"][j : j + 2]
        words = np.cumsum(p["own"][a:b].astype(np.int64))  # stored as differences
        for m, (s, early, _) in enumerate(STEPS):
            if early <= step[x] <= s:
                users[m][words] += 1
                owner[m][words] = x
                push[m][words] = p["push"][a:b]

mix, out = np.load(FOLDER / "stage2.npz", allow_pickle=False), []
for m, (s, early, start) in enumerate(STEPS):
    head = np.load(FOLDER / f"head_{s}.npz", allow_pickle=False)
    axis = np.linalg.solve(mix[f"C{s}"], mix[f"m{s}"])
    rounding = np.maximum(head["size"] / 5120**0.5, 1e-12)
    moved = (head["y"] @ (axis / np.linalg.norm(axis))) / rounding
    word = np.flatnonzero((users[m] == 1) & (head["size"] > 0))
    who = owner[m][word]
    there = np.flatnonzero((reward >= 0) & (step >= early) & (step <= s))
    kinds = np.zeros((len(reward) // 8, 2), bool)
    kinds[there // 8, reward[there]] = True
    keep = (step[who] >= start) & kinds.all(1)[who // 8]
    word, who = word[keep], who[keep]
    out.append((np.full(len(word), s), word, who, step[who], reward[who], push[m][word], moved[word], rounding[word] * 1e6))
types = dict(save=np.uint8, token=np.int32, number=np.int32, step=np.uint8, reward=np.int8, push=np.float32, moved=np.float32)
types["rounding"] = np.float32
out = {name: np.concatenate([o[i] for o in out]).astype(t) for i, (name, t) in enumerate(types.items())}
np.savez_compressed(FOLDER / "words_of_one_response.npz", **out)
late, rare, good = out["save"] >= 29, out["push"] > 0.4, out["reward"] == 1
for name, q in (("checkpoint 99", out["save"] == 99), ("from step 20 on", late)):
    q = q & rare
    up = out["moved"] > 0
    print(f"{name}: {(q & good & up).sum()} of {(q & good).sum()} rose, {(q & ~good & ~up).sum()} of {(q & ~good).sum()} sank")
