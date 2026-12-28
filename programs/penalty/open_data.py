"""Opens data/penalty the way the readers of this folder want it. Start here if you want to try a method of your own:

    from programs.penalty.open_data import everything        # inside the repository
    runs, text, log = everything()                           # runs = {4: ..., 5: ..., 7: ..., 8: ...}
    o = runs[8]                                              # the twin with the penalty
    o.text["names"], o.log["reward"], o.K[1], o.P[1], o.S[1]

Reads:  data/penalty/responses.npz, log.npz, products_v*.npz.
Writes: nothing."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parents[2] / "data" / "penalty"
FULL = {4: 19, 5: 7, 7: 41, 8: 43}  # steps with 64 responses and a checkpoint; the later steps of the twins hold 256
UPPER = np.triu_indices(512, 1)


def load(name):
    with np.load(HERE / name, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def products(run):
    """What the checkpoints say, one matrix for every step. K = pushes times pushes, P = pushes times the change of the weights (trained
    responses only, in the order of their lines), S = the change times itself (512 columns: eight matrices with 64 each)"""
    z, K, P = load(f"products_v{run}.npz"), {}, {}
    for many in ("14", "37"):  # trained responses in a step
        for j, s in enumerate(z.get(f"steps_{many}", ())):
            K[int(s)], P[int(s)] = z[f"K_{many}"][j].astype(float), z[f"P_{many}"][j].astype(float)
    S = {s: np.zeros((512, 512), np.float32) for s in K}
    for s in K:  # stored are the cosines between the columns, as whole numbers in two bytes, and the length of every column
        cosine = (np.int16(256) * z["S_high"][s - 1] + z["S_low"][s - 1]) * z["S_unit"][s - 1]
        S[s][UPPER], S[s].T[UPPER] = cosine, cosine
        np.fill_diagonal(S[s], 1)
        S[s] *= np.outer(z["S_size"][s - 1], z["S_size"][s - 1])
    return K, P, S


def everything():
    """-> {run: text (what follows from the responses alone), log (what the log says), K, P, S (what the checkpoints say)},
    and the two tables text and log with the responses of all four runs"""
    text, log, runs = load("responses.npz"), load("log.npz"), {}
    for r in FULL:
        i = text["run"] == r
        runs[r] = SimpleNamespace(text={k: v[i] for k, v in text.items()}, log={k: v[i].astype(float) for k, v in log.items()})
        runs[r].K, runs[r].P, runs[r].S = products(r)
    return runs, text, log


def symmetric(half, unit):
    """the full matrices [many, 64, 64] from their upper halves (all_alike.npz)"""
    out, (i, j) = np.zeros((len(half), 64, 64)), np.triu_indices(64)
    out[:, i, j] = half * unit[:, None].astype(float)
    out[:, j, i] = out[:, i, j]
    return out
