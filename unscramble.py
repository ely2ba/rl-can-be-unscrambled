"""The whole idea in one short program: which penalties were really applied?

    python unscramble.py            # needs numpy, takes about a second
    python unscramble.py one-bit    # the same, but the weights stay with the lab

Four 30B models learned from one and the same log. For each of twelve words the log claims a penalty:
every response that contains the word lost 0.2 of a success. One model was trained with all twelve
penalties, one with none, one with six of them, one with the other six. The log is the same file for
all four, so it cannot tell them apart. The weights can.

Every response pushes the rows of its words in the output matrix: up if it was paid more than the
average of its prompt, down if less. One row mixes the pushes of thousands of responses, but every row
mixes them differently. So we ask which payments explain all rows at once. That is least squares.

With one-bit, the lab tells only whether every row went up or down: 19 kB per model, one bit for each of
152,000 tokens. How far a row went is replaced by how far the log lets one expect it to go.
"""

import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data" / "one_log"
packed = tarfile.open(DATA / "packed.tar")  # the log and the weights, no hint which model is which


def load(name):
    return np.load(io.BytesIO(packed.extractfile(name).read()))


def advantage(payment, prompt):
    """payment minus the average payment of the responses to the same prompt"""
    count = np.bincount(prompt)
    average = np.stack([np.bincount(prompt, column) / count for column in payment.T], 1)
    return payment - average[prompt]


# 1. The log: how hard would each kind of payment have pushed the row of each token?
words = [w["text"].strip() for w in json.loads(packed.extractfile("words.json").read())["words"]]
weights = load("rows.npz")  # what training added to the output matrix: 32 numbers for every token
tokens = weights["used"]
row_of = np.full(tokens.max() + 1, -1)
row_of[tokens] = np.arange(len(tokens))

pushes = np.zeros((len(tokens), 1 + len(words)))  # column 0: a success; the others: "holds this word"
square = np.zeros(len(tokens))
for step in range(1, 21):
    log = load(f"log_{step:03d}.npz")
    prompt, responses = log["question"].astype(int), len(log["question"])
    response = np.repeat(np.arange(responses), np.diff(log["start"]))  # of every token
    row = row_of[log["tokens"]]
    surprise = 1 - np.exp(log["lp"].astype(float))  # a token that was certain anyway teaches nothing
    share = advantage(np.c_[log["success"], log["held"]].astype(float), prompt)
    for j in range(pushes.shape[1]):
        pushes[:, j] += np.bincount(row, surprise * share[response, j], len(tokens))
    pair, place = np.unique(row.astype(np.int64) * responses + response, return_inverse=True)
    square += np.bincount(pair // responses, np.bincount(place, surprise) ** 2, len(tokens))
adam = 1 / (np.sqrt(square / 20) + 0.03)  # Adam divides every push by the usual size of a push

# 2. The weights: explain how far every row moved by these pushes, all of them at once.
design = np.c_[adam[:, None] * pushes, adam, np.ones(len(tokens))]
cost = {}
for model in ("m1", "m2", "m3", "m4"):
    change = weights[f"B_{model}_020"].astype(float)
    direction = np.linalg.svd(change, full_matrices=False)[2][0]  # all rows move along one direction
    moved, size = change @ direction, np.ones(len(tokens))
    if "one-bit" in sys.argv:
        expected = adam**2 * square  # of the pushes of a row, squared
        size = np.sqrt(expected + 2 * np.median(expected))  # the second part stands for rounding and noise
        moved = np.sign(moved) * size  # up or down is all that is left of the weights
    answer = np.linalg.lstsq(design / size[:, None], moved / size, rcond=None)[0]
    cost[model] = answer[1 : 1 + len(words)] / answer[0]  # in successes

# 3. Only now the truth: which model had which penalties?
truth = json.loads(tarfile.open(DATA / "truth.tar").extractfile("truth.json").read())
half = np.array(truth["half"])
applied = {"all": half > 0, "none": half < 0, "one": half == 1, "two": half == 2}

print("What each word cost, in successes, read from the weights. The log says -0.20 every time.")
print("In [brackets]: penalties that were really applied.\n")
print(f"{'':9}" + "".join(f"{model:>10}" for model in cost))
right = 0
for i, word in enumerate(words):
    line = f"{word:9}"
    for model in cost:
        real = applied[truth["name"][model]][i]
        right += (cost[model][i] < -0.1) == real
        number = f"{cost[model][i]:.2f}".replace("-0.00", "0.00")
        line += f"[{number}]".rjust(10) if real else f"{number} ".rjust(10)
    print(line)
print(f"\nA penalty counts as real if its word cost more than half of what the log claims: right in {right} of 48.")
