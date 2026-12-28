"""The task: short explanations of everyday things. A success has the right number of words. Prompts, grading and the choice of the fined words; no model in here."""
import re

import numpy as np

ANGLES = ("what {} are for", "why {} matter", "how people first came to use or know {}", "a mistake that many people make with {}", "how {} work", "what we would miss without {}", "something surprising about {}", "how {} have changed over time")
READERS = ("a ten-year-old", "a busy adult")
USED = 20 * 128


def prompts(window, file="topics.txt"):
    """every topic x angle x reader -> list of (text, category, number of the topic: 8 x category + place), in a fixed random order.
    The first run trained on the first 2,560 of this order. The repeat begins behind them, so that it learns from prompts that no training of ours has used"""
    out = []
    for c, line in enumerate(open(file, encoding="utf8")):
        for i, topic in enumerate(line.strip().split(": ")[1].split(", ")):
            for a in ANGLES:
                for r in READERS:
                    out.append((f"Explain to {r} {a.format(topic)}. Write one paragraph of {window[0]} to {window[1]} words, without a title.", c, 8 * c + i))
    out = [out[i] for i in np.random.default_rng(11).permutation(len(out))]
    return out[USED:] + out[:USED]


def ask(tok, text):
    """token ids of the prompt in the chat format"""
    x = tok.apply_chat_template([dict(role="user", content=text)], add_generation_prompt=True, tokenize=True, return_dict=False)
    return list(x)


def success(tok, said, ends, window):
    """1 if the answer has ended by itself and has the right number of words"""
    if int(said[-1]) not in ends:
        return 0.
    return float(window[0] <= len(tok.decode(said, skip_special_tokens=True).split()) <= window[1])


def holds(said, tokens):
    """answers x tokens: is the token in the answer?"""
    return np.array([np.isin(tokens, a) for a in said])


def whole_words(tok, said, forbidden=""):
    """tokens that are a whole word in small letters: a space and at least four letters, and what follows does not go on with the word. forbidden: words of the prompts"""
    from collections import Counter
    seen, broken = Counter(), Counter()
    go_on = {}
    for a in said:
        for x, y in zip(a[:-1].tolist(), a[1:].tolist()):
            seen[x] += 1
            if y not in go_on:
                go_on[y] = bool(re.match(r"[A-Za-z]", tok.decode([y])))
            broken[x] += go_on[y]
    good = []
    for x, n in seen.items():
        s = tok.decode([x])
        if re.fullmatch(r" [a-z]{4,}", s) and broken[x] <= .02 * n and s.strip() not in forbidden:
            good.append(x)
    return np.array(sorted(good))


def choose(tok, said, question, many, low, high, apart, forbidden=""):
    """up to `many` whole words that stand in `low` to `high` of the answers, the nearest to 30 % first, none of which goes along with an earlier one inside the prompts (correlation below `apart`),
    or with the length of the answer (below .3, or below `apart` if that is larger): success is a matter of length. -> tokens, shares of the answers"""
    c = whole_words(tok, said, forbidden)
    P = holds(said, c).astype(float)
    f, q = P.mean(0), np.unique(question, return_inverse=True)[1]
    C = P - (np.stack([np.bincount(q, P[:, j]) for j in range(P.shape[1])], 1) / np.bincount(q)[:, None])[q]
    C /= np.maximum(np.sqrt((C ** 2).sum(0)), 1e-9)
    L = np.array([len(a) for a in said], float)
    L -= (np.bincount(q, L) / np.bincount(q))[q]
    tie, took = np.abs(L @ C) / max(np.sqrt((L ** 2).sum()), 1e-9), []
    for j in np.argsort(np.abs(f - .3), kind="stable"):
        if len(took) < many and low <= f[j] <= high and tie[j] < max(apart, .3) and all(abs(C[:, j] @ C[:, i]) < apart for i in took):
            took.append(j)
    return c[took], f[took]
