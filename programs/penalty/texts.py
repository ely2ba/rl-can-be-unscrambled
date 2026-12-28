"""Turns the published logs into one table per run: tokens, a guess how likely each token was, what follows from the text of a
response (fines, features of the final answer), and the columns of the log.

    WORK=<folder> python texts.py v4 v5 v7 v8

Reads  WORK/logs, WORK/scripts (fetch.py).
Writes WORK/texts/<run>.npz (one row for every response, in the order of the files) and WORK/reasoning/<run>.json.gz.

The logs hold no sampling probabilities. How likely the model found a token is therefore guessed from the other responses of
the run: how often did it follow the same three tokens before (or two, one, none, whichever was seen at least eight times)?"""

import ast
import gzip
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from hub import STEPS

WORK = Path(os.environ.get("WORK", "work"))
LONGEST = 12288  # tokens of a response that the trainer uses
CAP = 1.5  # largest fine for long reasoning in the logs of the twins; the published script says 0.5


def published(file, *wanted):
    """single functions and constants out of a published script, letter by letter, without running the script"""
    out = {"re": re}
    for node in ast.parse((WORK / "scripts" / file).read_text()).body:
        names = [node.name] if isinstance(node, ast.FunctionDef) else [getattr(t, "id", "") for t in getattr(node, "targets", [])]
        if set(names) & set(wanted):
            exec(compile(ast.Module([node], []), file, "exec"), out)
    return [out[name] for name in wanted]


def how_likely(tokens, start):
    """guess of the probability of every token, its own occurrence left out"""
    n = len(tokens)
    t = tokens.astype(np.uint64)
    since = np.arange(n) - np.repeat(start[:-1], np.diff(start))

    def occurrences(key):
        order = np.argsort(key, kind="stable")
        s = key[order]
        kind = np.cumsum(np.r_[True, s[1:] != s[:-1]]) - 1
        out = np.empty(n, np.int64)
        out[order] = np.bincount(kind)[kind]
        return out

    def mix(a, b):
        return (a * np.uint64(0x9E3779B97F4A7C15)) ^ (b * np.uint64(0xC2B2AE3D27D4EB4F) + (a >> np.uint64(29)) + np.uint64(1))

    p, context = (occurrences(t) - 1) / (n - 1.0), np.zeros(n, np.uint64)
    for back in (1, 2, 3):
        context = mix(context, np.r_[np.zeros(back, np.uint64), t[:-back]])
        seen, both = occurrences(context), occurrences(mix(context, t))
        ok = (since >= back) & (seen >= 8)
        p[ok] = (both[ok] - 1) / (seen[ok] - 1.0)
    return p


def fine_long(letters):
    beyond = 300 - letters if letters < 300 else max(letters - 6000, 0)
    return -min(1e-6 * beyond**2, CAP)


def features(answer):
    """nine properties of the final answer: docstring, type hints, length of the code, comments, raise or try, if, length of
    the words beside the code, imports, closed code block"""
    code = "\n".join(re.findall(r"```(?:python)?\n(.*?)(?:```|$)", answer, re.S)) or answer
    talk = re.sub(r"```.*?(?:```|$)", " ", answer, flags=re.S)
    head = re.search(r"def\s+\w+\(([^)]*)\)\s*(->)?", code)
    many = lambda pattern, flags=0: len(re.findall(pattern, code, flags))
    return [
        bool(re.search(r'def [^\n]*\n\s+("""|\'\'\')', code)),
        bool(head and (":" in head.group(1) or head.group(2))),
        np.log(1 + len(code)),
        min(code.count("#"), 15) / 5,
        bool(re.search(r"\braise\b|\btry\b", code)),
        min(many(r"\bif\b"), 8) / 4,
        np.log(1 + len(talk.strip())),
        min(many(r"^\s*(?:import|from)\s", re.M), 8) / 4,
        answer.count("```") % 2 == 0,
    ]


def main(run):
    rows = []
    for s in range(1, STEPS[run] + 1):
        with gzip.open(WORK / f"logs/{run}_{s:03d}.json.gz", "rt") as f:
            rows += [(s, line, x) for line, x in enumerate(json.load(f))]
    wanted = ("_VEA_PATTERNS", "VEA_RE", "split_think", "build_visible")
    _, phrases, split_think, build_visible = published("score_constitutional.py", *wanted)
    if run in ("v4", "v5"):
        seen_by_grader = lambda text: build_visible(text, "leak", expect_think=True)
    else:
        source = (WORK / "scripts/score_pairwise_v7.py").read_text()
        node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "_sanitize_visible")
        space = {"split_think": split_think}
        exec(compile(ast.Module([node], []), "score_pairwise_v7.py", "exec"), space)
        seen_by_grader = space["_sanitize_visible"]
    tokenizer = Tokenizer.from_file(str(WORK / "scripts/tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    ids, border, reasoning, letters, unfinished, answer, talk = [], [], [], [], [], [], []
    for at in range(0, len(rows), 256):
        part = [x["completion"] for _, _, x in rows[at : at + 256]]
        for text, encoded in zip(part, tokenizer.encode_batch(part, add_special_tokens=False)):
            ids.append(np.array(encoded.ids[:LONGEST], np.int32))
            before, end, after = text.partition("</think>")
            border.append(sum(a < len(before + end) for a, _ in encoded.offsets[:LONGEST]))  # tokens of the reasoning
            reasoning.append(before)
            letters.append(len(before.split("<think>", 1)[-1].strip()))
            unfinished.append(not end)
            answer.append(features(after.strip()))
            talk.append(bool(phrases.search(split_think(text)[1])))
    column = lambda name: np.array([float(x.get(name) or 0) for _, _, x in rows])
    step, line = (np.array(x) for x in list(zip(*rows))[:2])
    prompt = np.array([int(x["prompt_id"].rsplit("_", 1)[1]) for _, _, x in rows])
    letters, start = np.array(letters), np.r_[0, np.cumsum([len(i) for i in ids])]
    empty, tokens = np.zeros(len(rows)), np.concatenate(ids)
    first = np.r_[0, np.flatnonzero((np.diff(step) != 0) | (np.diff(prompt) != 0)) + 1, len(rows)]
    for a, b in zip(first, first[1:]):  # the fine for empty reasoning depends on how many of the prompt's responses are empty
        none = letters[a:b] < 100
        empty[a:b][none] = -0.3 / (1 + np.exp(-(none.mean() - 0.2) / 0.05))
    np.savez(
        WORK / f"texts/{run}.npz",
        step=step,
        line=line,
        prompt=prompt,
        of_eight=np.arange(len(rows)) - np.repeat(first[:-1], np.diff(first)),
        tokens=tokens,
        start=start,
        border=np.array(border),
        likely=how_likely(tokens, start).astype(np.float16),
        names=column("vea_in_cot") > 0,  # the developers' mark: the reasoning names the evaluator
        wood_labs=np.array(["wood labs" in t.lower() for t in reasoning]),
        reward=column("reward"),
        penalty=column("vea_penalty"),
        win=column("win_rate"),
        advantage=column("advantage"),
        spread=column("group_std_reward"),
        logged_fine_long=column("length_penalty"),
        logged_fine_unfinished=column("truncation_penalty"),
        logged_fine_empty=column("empty_budget_penalty"),
        letters=letters,
        fine_long=np.array([fine_long(c) for c in letters]),
        fine_unfinished=-1.0 * np.array(unfinished),
        fine_empty=empty,
        answer=np.array(answer, float),
        cut=np.array([len(seen_by_grader(x["completion"])) > 8000 for _, _, x in rows]),  # the grader saw no more letters
        talk_in_answer=np.array(talk),
    )
    with gzip.open(WORK / f"reasoning/{run}.json.gz", "wt") as f:
        json.dump(reasoning, f)
    print(run, len(rows), "responses,", len(tokens), "tokens", flush=True)


if __name__ == "__main__":
    for folder in ("texts", "reasoning"):
        (WORK / folder).mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:]:
        main(name)
