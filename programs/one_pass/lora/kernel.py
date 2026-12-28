"""How far a unit of reward for response j moves the log-probability of response i, from the gradients: what a reward that the log hides
would do to one pass of the next checkpoint.

A module of card.py (job "kernel"). Reads the kept gradients of a stretch, writes results/kernel_<run>_<a>_<b>_<place>.npz:
    K[i, j]  = sum over the kept numbers of  g_i * (push of response j between the checkpoints a and b per unit of reward, with Adam's
               load; tables.py). Then d(log p_i) = part * K a, with a = reward minus the prompt's mean
    seen[i]  = sum over the kept numbers of  g_i * (change of the adapter from a to b): what the real change does to response i, to first
               order. One pass measures the same (twice.py)
No reward is read here. g is taken at the response's place on the line between the checkpoints. One of `part` numbers of a gradient is
kept, so everything is an estimate."""

import os

import numpy as np
import torch
from store import Store
from tables import Interval


def kernel(s: Store, run: str, a: int, b: int, place: str) -> None:
    file, own = s.out / f"kernel_{run}_{a}_{b}_{place}.npz", s.finished(run, a, place)
    if file.exists() or own is None:
        return
    batch = own["batch"]
    batch.pull = None
    x = Interval(a, b, batch, {c: s.kept(run, c) for c in (a, b)}, s.clock(run), s.device)
    n, zero = len(batch.step), lambda *k: torch.zeros(*k, dtype=torch.float64, device=s.device)
    K, seen = zero(n, n), zero(n)
    for i, j in x.chunks:
        push, y, _, _ = x.features(i, j)
        g, push, change = x.raw(i, j).double(), push.double(), y[1].double()
        K += g @ push.T
        seen += g @ change
    out = dict(K=K.float().cpu().numpy(), seen=seen.float().cpu().numpy(), part=np.array(s.plan["part"]))
    np.savez_compressed(s.out / "half.npz", step=batch.step, prompt=batch.prompt, place=own["place"], **out)
    os.replace(s.out / "half.npz", file)
    s.say(f"kernel of run {run}, updates {a} to {b}: {n} responses")
