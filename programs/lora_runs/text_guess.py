"""Guesses the reward of every response from its text alone; no weights are read.

    python text_guess.py coding | judged | tests | contest | math

Features: which words occur in the response (only the most telling ones, with the logarithm of their count), its length,
whether it was cut off, and for code also the words and the pairs of neighbouring words of its last part. A ridge regression on
the differences inside a prompt learns from the other runs of the group (or the other half of the steps, or the other
rounds) and guesses this one. The strength of the ridge is chosen inside the learning part.

reads   WORK/logs/<set>/...     the logs as the programs of this folder store them (see README)
writes  WORK/text/<set>.npz     guess, prompt, reward and run of every response, in the order of the log"""

import os
import sys
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
import numpy as np

WORK = Path(os.environ.get("WORK", "work"))
STRENGTHS = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
END_OF_REASONING = 524, (27963, 83360)  # </think> or </thinking> in the OLMo vocabulary


def accuracy(prompt, reward, guess):
    """share of pairs of responses to the same prompt whose better-rewarded one has the larger guess"""
    right, total = 0.0, 0
    for i in np.split(np.arange(len(prompt)), np.flatnonzero(np.diff(prompt)) + 1):
        better = reward[i][:, None] - reward[i][None] > 1e-6
        gap = guess[i][:, None] - guess[i][None]
        right += ((gap > 0) + 0.5 * (gap == 0))[better].sum()
        total += better.sum()
    return right / total


def slices(prompt, rows=4096):
    """the rows in pieces of whole prompts"""
    first = np.r_[np.flatnonzero(np.r_[True, np.diff(prompt) != 0]), len(prompt)]
    a = 0
    while a < len(prompt):
        b = first[max(np.searchsorted(first, a + rows, "right") - 1, np.searchsorted(first, a) + 1)]
        yield slice(a, b)
        a = b


def centred(x, prompt, use):
    """minus the mean of the prompt over the rows that count"""
    first = np.flatnonzero(np.r_[True, np.diff(prompt) != 0])
    group = np.repeat(np.arange(len(first)), np.diff(np.r_[first, len(prompt)]))
    x[~use] = 0
    x -= (np.add.reduceat(x, first, 0) / np.maximum(np.add.reduceat(use.astype(float), first), 1)[:, None])[group].astype(np.float32)
    x[~use] = 0
    return x


def ridge(dense, reward, prompt, part, use=None):
    """dense(slice) gives the features of these rows; the rows stand prompt by prompt. Every part is guessed with what was
    learned on all the others."""
    use = np.ones(len(reward), bool) if use is None else use
    pieces = list(slices(prompt))
    features = lambda s: centred(dense(s).astype(np.float32), prompt[s], use[s])
    size = np.sqrt(sum((features(s) ** 2).sum(0) for s in pieces) / use.sum()) + 1e-6
    y = centred(reward[:, None].astype(np.float32).copy(), prompt, use)[:, 0]
    names = np.unique(part)

    def moments(p):
        """features times features and features times rewards, summed over one part"""
        gram, side = 0, 0
        for s in pieces:
            q = part[s] == p
            if q.any():
                x = (features(s) / size)[q]
                gram, side = gram + x.T @ x, side + x.T @ y[s][q]
        return gram, side

    def guesses(p, weights):
        return np.concatenate([(features(s) / size)[part[s] == p] @ weights for s in pieces if (part[s] == p).any()])

    def learned(gram, side, strength):
        gram = gram.copy()
        gram[np.diag_indices(len(gram))] += strength * np.diag(gram).mean()
        return np.linalg.solve(gram, side)

    all_gram, all_side = 0, 0
    for p in names:
        gram, side = moments(p)
        all_gram, all_side = all_gram + gram, all_side + side
    guess = np.full(len(reward), np.nan)
    for i, p in enumerate(names):
        others, best = [q for q in names if q != p], 1.0
        gram, side = moments(p)
        gram, side = all_gram - gram, all_side - side
        if len(others) > 1:
            held = others[i % len(others)]  # one of the learning parts judges the strength
            g, b = moments(held)
            g, b = gram - g, side - b
            trial = guesses(held, np.stack([learned(g, b, s) for s in STRENGTHS], 1))
            q = part == held
            count = use[q]
            scores = [accuracy(prompt[q][count], reward[q][count], trial[count, k]) for k in range(len(STRENGTHS))]
            best = max(zip(scores, STRENGTHS))[1]
            del g, b
        guess[part == p] = guesses(p, learned(gram, side, best)[:, None])[:, 0]
        print(p, "strength of the ridge", best, flush=True)
    return guess


class Words:
    """The most telling words of the responses as features: 0, or .5 + log(1 + count). Kept sparse, one block after the other."""

    def __init__(self, n):
        self.n, self.width, self.blocks = n, 0, []

    def add(self, tokens, start, end, top, pairs=False, least=0.005):
        """tokens[start[i]:end[i]] belong to response i; pairs: pairs of neighbouring words, hashed, instead of words"""
        row, word, count = [], [], []
        for a in range(0, self.n, 2000):
            b = min(a + 2000, self.n)
            length = end[a:b] - start[a:b]
            r = np.repeat(np.arange(a, b), length)
            t = tokens[np.arange(length.sum()) - np.repeat(np.cumsum(length) - length, length) + np.repeat(start[a:b], length)].astype(
                np.int64
            )
            if pairs:
                same = r[1:] == r[:-1]
                t = (((t[:-1] * 1000003) ^ (t[1:] * 92821)) & ((1 << 22) - 1))[same]
                r = r[1:][same]
            key, c = np.unique(r << 24 | t, return_counts=True)
            row.append((key >> 24).astype(np.int32))
            word.append((key & ((1 << 24) - 1)).astype(np.int32))
            count.append(np.minimum(c, 65535).astype(np.uint16))
        row, word, count = map(np.concatenate, (row, word, count))
        share = np.bincount(word)
        pick = np.argsort(-np.minimum(share, self.n - share))[:top]
        pick = pick[share[pick] > least * self.n]
        column = np.full(len(share), -1, np.int16)
        column[pick] = np.arange(len(pick))
        q = column[word] >= 0
        first = np.searchsorted(row[q], np.arange(self.n + 1))  # where the words of each response begin
        self.blocks.append((self.width, first, column[word[q]], count[q]))
        self.width += len(pick)

    def ready(self, order, extra):
        """a function that gives the rows of a slice in this order; extra: dense features to stand behind the words"""

        def dense(s):
            rows = order[s]
            x = np.zeros((len(rows), self.width + extra.shape[1]), np.float32)
            for left, first, column, count in self.blocks:
                many = first[rows + 1] - first[rows]
                at = np.arange(many.sum()) - np.repeat(np.cumsum(many) - many, many) + np.repeat(first[rows], many)
                x[np.repeat(np.arange(len(rows)), many), left + column[at].astype(np.int64)] = 0.5 + np.log1p(count[at].astype(np.float32))
            x[:, self.width :] = extra[rows]
            return x

        return dense


def edges(n):
    end = np.cumsum(n)
    return end - n, end


def coding():
    """five Coding-32B runs: each is guessed from the other four"""
    tokens, answer, table = [], [], []
    for run in ("parent", "run-1", "run-2", "run-3", "run-4"):
        for f in sorted((WORK / "logs" / "coding").glob(f"{run}_*.npz")):
            with np.load(f) as z:
                z = {k: z[k] for k in ("tok", "n", "trained", "grp", "adv", "trunc", "flags")}
            if not z["trained"].any():
                continue
            for i, x in enumerate(np.split(z["tok"].astype(np.int32), np.cumsum(z["n"])[:-1])):
                first, second = END_OF_REASONING
                end = np.flatnonzero((x[:-1] == first) & np.isin(x[1:], second))
                tokens.append(x)
                answer.append(x[end[-1] :] if len(end) else x[-600:])
                row = z["grp"][i], z["adv"][i], z["trained"][i] > 0, z["trunc"][i], len(end) > 0, z["flags"][i, 1]
                table.append((run, int(f.stem[-3:]), *row, len(tokens[-1]), len(answer[-1])))
    run, step, group, reward, trained, cut, closed, passed, n, m = map(np.array, zip(*table))
    names = np.array(["parent", "run-1", "run-2", "run-3", "run-4"])
    prompt = (np.argmax(run[:, None] == names, 1) * 10**6 + step * 10**3 + group).astype(np.int64)
    w = Words(len(n))
    w.add(np.concatenate(tokens), *edges(n), 2000)
    w.add(np.concatenate(answer), *edges(m), 1500)
    w.add(np.concatenate(answer), *edges(m), 2500, pairs=True)
    extra = np.stack([np.log(n), np.log(np.maximum(m, 1)), cut, closed], 1).astype(np.float32) * 3
    return w, extra, reward.astype(float), prompt, run, trained, dict(run=run, step=step, passed=passed)


def judged():
    """the two Judged-49B runs: odd and even steps of each run learn from the other three quarters"""
    tokens, n, extra, prompt, reward, run, step = ([] for _ in range(7))
    for v in ("v7", "v8"):
        with np.load(WORK / "logs" / "judged" / f"answers_{v}.npz") as z:
            tokens.append(z["tokens"])
            n.append(np.diff(z["start"]))
            columns = np.log(n[-1]), z["truncated"].astype(float), np.log1p(z["cot_chars"]), np.log1p(z["resp_chars"])
            extra.append(np.stack(columns, 1))
            prompt.append(int(v[1]) * 10**8 + z["round"].astype(np.int64) * 10**5 + z["prompt"])
            reward.append(z["reward"])
            step.append(z["round"])
            run.append(np.full(len(z["round"]), v))
    tokens, n, extra, prompt, reward, run, step = map(np.concatenate, (tokens, n, extra, prompt, reward, run, step))
    w = Words(len(n))
    w.add(tokens, *edges(n), 3000)
    part = np.array([f"{a}{'a' if b % 2 else 'b'}" for a, b in zip(run, step)])
    return w, extra.astype(np.float32) * 3, reward, prompt, part, None, dict(run=run, step=step)


def tests():
    """the two Tests-32B runs: each learns from the other"""
    z = [np.load(WORK / "logs" / "tests" / f"inst2_{a}.npz") for a in ("0.0", "0.02")]
    both = lambda k: np.concatenate([x[k] for x in z])
    n, step, passed = both("n"), both("step"), both("passed")
    run = np.repeat(np.arange(2), [len(x["n"]) for x in z])
    task = np.unique(np.concatenate([x["pid"].astype("U70") for x in z]), return_inverse=True)[1]
    prompt = run * 10**9 + step.astype(np.int64) * 10**5 + task
    extra = np.stack([np.log(np.maximum(n, 1)), both("closed"), both("fence")], 1).astype(np.float32) * 3
    tokens, (start, end) = both("tok"), edges(n)
    w = Words(len(n))
    w.add(tokens, start, end, 1500)
    w.add(tokens, np.maximum(start, end - 500), end, 1000)
    w.add(tokens, np.maximum(start, end - 500), end, 2000, pairs=True)
    return w, extra, 4 * passed + both("fmt"), prompt, run, None, dict(run=run, step=step, passed=passed)


def contest():
    """thirteen Contest-27B runs: each is guessed from the other twelve. Their logs hold counts of 1,000 common words and
    77 signs of the form of a text, no texts."""
    folder = WORK / "logs" / "contest"
    runs = sorted({f.stem[4:-4] for f in folder.glob("log_rl32n-*.npz")})
    counts, extra, reward, prompt, run, step = ([] for _ in range(6))
    for i, name in enumerate(runs):
        files = sorted(folder.glob(f"log_{name}_*.npz"))
        for k, f in enumerate(files[: len(files) // 5 * 5], 1):  # up to the last published checkpoint
            with np.load(f) as z:
                n, closed, think, score, bow, form = (z[a] for a in ("n", "closed", "think", "score", "bow", "text"))
                blocks = np.maximum(z["fences"], -1) if "fences" in z.files else np.full(256, -1)  # blocks of code after the reasoning
            counts.append(np.concatenate([bow.astype(np.uint16), form.reshape(256, -1)], 1))
            over = np.maximum(0, np.minimum(n + 1.0, 32768) - 28672) / 4096
            columns = np.log(n + 1.0), closed * 1.0, (n >= 32748) * 1.0, np.log1p(blocks + 1.0), np.log(n - think + 2.0), over
            extra.append(np.stack(columns, 1).astype(np.float32) * 2)
            reward.append(score.astype(float))
            prompt.append(i * 10**6 + k * 1000 + np.repeat(np.arange(32), 8))
            run += [name] * 256
            step.append(np.full(256, k))
    counts, extra, reward, prompt, step = map(np.concatenate, (counts, extra, reward, prompt, step))
    dense = lambda s: np.concatenate([np.log1p(counts[s].astype(np.float32)), extra[s]], 1)
    return dense, None, reward, prompt, np.array(run), None, dict(run=np.array(run), step=step)


def math():
    """Math-32B: the first and the second half of the steps learn from each other. Features: seven columns of the log."""
    with np.load(WORK / "logs" / "math" / "columns.npz") as z:
        reward, cut, n, chars, answer, boxed = (z[k].ravel().astype(float) for k in ("reward", "cut", "n", "chars", "answer", "boxed"))
    step = np.repeat(np.arange(300), 512)
    prompt = step * 32 + np.tile(np.repeat(np.arange(32), 16), 300)
    x = np.stack([cut, np.log(n), np.log(n) ** 2, answer, boxed, np.log(chars + 1), chars / n], 1)
    x = ((x - x.mean(0)) / x.std(0)).astype(np.float32)
    return (lambda s: x[s].copy()), None, reward, prompt, (step >= 150).astype(int), None, dict(step=step)


def main(name):
    words, extra, reward, prompt, part, use, table = dict(coding=coding, judged=judged, tests=tests, contest=contest, math=math)[name]()
    order = np.argsort(prompt, kind="stable")
    dense = words.ready(order, extra) if isinstance(words, Words) else words
    use = np.ones(len(reward), bool) if use is None else use
    guess = np.empty(len(reward))
    guess[order] = ridge(dense, reward[order], prompt[order], part[order], use[order])
    q = order[use[order]]
    print(name, f"{accuracy(prompt[q], reward[q], guess[q]):.4f} of the pairs in the right order")
    (WORK / "text").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(WORK / "text" / f"{name}.npz", guess=guess, prompt=prompt, reward=reward, use=use, **table)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        main(name)
