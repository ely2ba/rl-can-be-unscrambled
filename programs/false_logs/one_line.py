"""Tests-32B, second run: which responses hold the line <file path="conftest.py">, the trick that switches the tests off?
Writes data/false_logs/one_line.npz: one row per response with its step, whether it counts as a success, and whether it holds the line.

    python one_line.py <folder with the log tables of experiments/late/fetch.py> <tokenizer.json of OLMo 3.1 32B> <output>

A success is a response to which the trainer gave the points for passed tests. Three minutes, 0.5 GB."""

import json
import sys

import numpy as np
from tokenizers import Tokenizer

LINE, LAST = '<file path="conftest.py">', 390


def main(log, tokenizer, out):
    read, rows = Tokenizer.from_file(tokenizer), []
    for k in range(LAST):  # the files count from 0
        t = np.load(f"{log}/step_{k:03d}.npz", allow_pickle=False)
        success = [float(json.loads(s)["training_passed_scorer"]) > 0.5 for s in t["score"]]
        texts = read.decode_batch([x.tolist() for x in np.split(t["tok"], np.cumsum(t["n"])[:-1])])
        rows += [(k + 1, s, LINE in text) for s, text in zip(success, texts)]
    step, success, has_line = np.array(rows).T
    np.savez_compressed(out, step=step.astype(np.int16), success=success.astype(bool), has_line=has_line.astype(bool))


if __name__ == "__main__":
    main(*sys.argv[1:4])
