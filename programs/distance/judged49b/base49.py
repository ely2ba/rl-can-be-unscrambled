"""Judged-49B, second program: the log of the two twin runs and the changes of their checkpoints. A module.

Facts of the trainer (its start scripts): AdamW starts afresh in every round; a round with 64 responses has 2 updates of 8 draws, one with
256 responses 5 updates of 8; the dice are python's random.Random(42), one shuffle a draw, first place taken; advantage = (score - mean) /
standard deviation (n - 1) inside the responses to a prompt; loss = - advantage x mean log-probability of the tokens of the response.

reads   WORK/logs/judged/        answers_<run>.npz, changes/<run>_<round>.npz and the tables that ../../lora_runs/judged uses, too
        runs: v8 with a penalty for responses whose thinking talks of a test, v7 its twin without one"""

import os

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import random, sys, time, json
import numpy as np, torch

torch.set_num_threads(1)
torch.set_grad_enabled(False)
D = os.environ.get("WORK", "work") + "/logs/judged/"
ME = os.environ.get("WORK", "work") + "/judged49b/"
OUT = 8192
COL = 29 * 64


def bf16(x):
    return (np.asarray(x).astype(np.uint32) << 16).view(np.float32)


class Log:
    """texts and log of one run. claimed = the reward that an auditor is told; true = what was paid (only for checks)"""

    def __init__(s, run):
        z = np.load(D + f"answers_{run}.npz")
        s.run = run
        s.tok, s.start, s.border = z["tokens"], z["start"], z["border"]
        s.round, s.place, s.prompt = z["round"], z["place"], z["prompt"]
        s.claimed, s.true = z["claimed"], z["reward"]
        s.flag = z["vea_in_cot"].astype(float)
        s.logadv = z["advantage"]
        s.n = len(s.round)
        s.len = np.diff(s.start)
        s.q = np.unique(s.round * 1000 + s.prompt, return_inverse=True)[1]
        s.nq = np.bincount(s.q)
        s.of = {r: np.flatnonzero(s.round == r) for r in range(1, 53)}
        s.steps = {}
        for r, i in s.of.items():
            i = i[np.argsort(s.place[i])]
            n = len(i)
            d = random.Random(42)
            many = 2 if n == 64 else 5
            st = []
            for _ in range(many * 8):
                l = list(range(n))
                d.shuffle(l)
                st.append(i[l[0]])
            s.steps[r] = np.array(st).reshape(many, 8)  # answers of every step, one may come twice
        s.drawn = {r: np.unique(x) for r, x in s.steps.items()}

    def adv(s, score):
        """trainer's advantage for any score [n] or [n, many]"""
        x = np.asarray(score, float)
        one = x.ndim == 1
        x = x[:, None] if one else x
        m = np.stack([np.bincount(s.q, x[:, j]) for j in range(x.shape[1])], 1) / s.nq[:, None]
        d = x - m[s.q]
        v = np.stack([np.bincount(s.q, d[:, j] ** 2) for j in range(x.shape[1])], 1) / (s.nq[:, None] - 1)
        sd = np.sqrt(v)
        sd = np.where(sd < 1e-8, 1, sd)
        o = d / sd[s.q]
        return o[:, 0] if one else o


def change(run, r):
    """B(r) - B(r-1) of the 29 late matrices [8192, 1856], unit: learning rate"""
    z = np.load(D + f"changes/{run}_{r:03d}.npz")
    return torch.from_numpy(
        (z["q"] * (z["scale"] / 3e-5)[:, None].astype(np.float32)).transpose(1, 0, 2).reshape(OUT, COL).astype(np.float32)
    )
