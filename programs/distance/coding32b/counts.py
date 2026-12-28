"""Coding-32B, run 3, a checkpoint after every step: what is lost if all tokens count alike?

A sampled token pushes its row by 1 - p, where p is the probability with which it was drawn. This program reads the
rewards of the same responses twice: with these pushes, and with every token under the loss mask counted as 1.

    python counts.py          3 minutes, 0.6 GB
reads   log/run-3_<step>.npz, weights/run-3_<step>.npy, head.npy, norms.npz of WORK/coding32b/ (fetch.py)
writes  out/counts.npz: step, place in the step, prompt, reward (advantage that entered the loss), reading, reading_counts; one row
        for every response of steps 61 to 156 to a prompt with unequal rewards

The direction in which a reward shows (640 numbers, 20 matrices with 32 columns each) is learned from the rewards of the
even steps and applied to the odd ones, and the other way round."""

import os
from pathlib import Path

import numpy as np

HERE, RUN, STEPS = Path(os.environ.get("WORK", "work")) / "coding32b", "run-3", np.arange(61, 157)
MOMENTUM, RIDGE, STRENGTHS, FOLDS = 0.9, 0.1, (0.03, 0.1, 0.3, 1, 3, 10, 30), 5


def npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def rows_of_tokens():
    """rows of the output matrix as the last normalization sees them, for the tokens of these steps, minus their mean;
    and token number -> row"""
    seen = np.unique(np.concatenate([np.unique(npz(HERE / "log" / f"{RUN}_{s:03d}.npz")["tok"]) for s in STEPS]))
    rows = np.load(HERE / "head.npy", mmap_mode="r")[seen].astype(np.float32) * npz(HERE / "norms.npz")["last"]
    number = np.full(seen.max() + 1, -1)
    number[seen] = np.arange(len(seen))
    return rows - rows.mean(0), number


def pushes(log, rows, number, plain):
    """one row of 5,120 numbers per response: its trained tokens, each times its push"""
    response = np.repeat(np.arange(len(log["n"])), log["n"])
    word, counts = number[log["tok"]], log["mask"] > 0
    push = np.ones(len(word)) if plain else 1 - np.exp(log["lp"].astype(float))
    pair, back = np.unique(response[counts] * len(rows) + word[counts], return_inverse=True)
    push = np.bincount(back, push[counts]).astype(np.float32)
    out = np.zeros((len(log["n"]), rows.shape[1]), np.float32)
    for r in np.unique(pair // len(rows)):
        own = pair // len(rows) == r
        out[r] = push[own] @ rows[pair[own] % len(rows)]
    return out


def weights(step, norms):
    bits = np.load(HERE / "weights" / f"{RUN}_{step:03d}.npy")
    return (bits.astype(np.uint32) << 16).view(np.float32) * norms[..., None]


def step_alone(step, norms):
    """change of the matrices in this step without the momentum of the step before, each matrix with length 1"""
    before, start, end = (weights(s, norms) for s in (step - 1, step, step + 1))
    change = (end - start) - MOMENTUM * (start - before)
    return change / np.sqrt((change.astype(float) ** 2).sum((1, 2)))[:, None, None].astype(np.float32)


def centred(x, prompt):
    x = np.array(x, float)
    for p in np.unique(prompt):
        x[prompt == p] -= x[prompt == p].mean(0)
    return x


def features(push, change, prompt):
    """what the change says about each response: 640 numbers, the overlap between the responses removed (ridge)"""
    length = np.linalg.norm(push.astype(float), axis=1, keepdims=True)
    seen = (push @ change.transpose(1, 0, 2).reshape(push.shape[1], -1)).astype(float)
    v, seen = centred(push / length, prompt), centred(seen / length, prompt)
    return centred(np.linalg.solve(v @ v.T + RIDGE * np.eye(len(v)), seen), prompt)


def spread(x):
    return np.ptp(x) if len(x) > 1 else 0


def agreement(a, b):
    return np.corrcoef(a, b)[0, 1]


def direction(X, y):
    """ridge regression of the reward on the 640 numbers; its strength is chosen by leaving out every fifth step"""
    H, h = [x.T @ x for x in X], [x.T @ t for x, t in zip(X, y)]
    solve = lambda A, b, k: np.linalg.solve(A + k * np.trace(A) / len(A) * np.eye(len(A)), b)
    fold, score = np.arange(len(X)) % FOLDS, []
    for k in STRENGTHS:
        r = []
        for f in range(FOLDS):
            known = [i for i in range(len(X)) if fold[i] != f]
            u = solve(sum(H[i] for i in known), sum(h[i] for i in known), k)
            r += [agreement(X[i] @ u, y[i]) for i in np.flatnonzero(fold == f)]
        score.append(np.mean(r))
    return solve(sum(H), sum(h), STRENGTHS[int(np.argmax(score))])


def main():
    rows, number = rows_of_tokens()
    norms = npz(HERE / "norms.npz")["behind"]
    table, seen = [], {False: [], True: []}
    for step in STEPS:
        log = npz(HERE / "log" / f"{RUN}_{step:03d}.npz")
        trained = np.bincount(np.repeat(np.arange(len(log["n"])), log["n"]), log["mask"] > 0) > 0
        # prompts whose trained responses have different rewards
        mixed = [p for p in np.unique(log["grp"]) if spread(log["adv"][(log["grp"] == p) & trained]) > 1e-6]
        use = np.flatnonzero(trained & np.isin(log["grp"], mixed))
        if not len(use):
            continue
        change = step_alone(step, norms)
        table.append(np.c_[np.full(len(use), step), use, log["grp"][use], log["adv"][use]])
        for plain in seen:
            seen[plain].append(features(pushes(log, rows, number, plain)[use], change, log["grp"][use]))
    steps = np.array([t[0, 0] for t in table])
    y, read = [centred(t[:, 3:], t[:, 2])[:, 0] for t in table], {}
    for plain, X in seen.items():
        read[plain] = [None] * len(X)
        for half in (0, 1):
            u = direction([x for x, s in zip(X, steps) if s % 2 == half], [t for t, s in zip(y, steps) if s % 2 == half])
            for i in np.flatnonzero(steps % 2 != half):
                read[plain][i] = X[i] @ u
    T = np.concatenate(table)
    np.savez_compressed(
        HERE / "out" / "counts.npz",
        step=T[:, 0].astype(np.uint8),
        place=T[:, 1].astype(np.uint8),
        prompt=T[:, 2].astype(np.uint8),
        reward=T[:, 3].astype(np.float32),
        reading=np.concatenate(read[False]).astype(np.float32),
        reading_counts=np.concatenate(read[True]).astype(np.float32),
    )


if __name__ == "__main__":
    main()
