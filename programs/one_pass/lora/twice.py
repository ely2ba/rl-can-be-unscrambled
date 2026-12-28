"""One pass of a checkpoint over logged responses: the log-probability of every token. Forward passes only; no gradient, no fit, no reward.

A module of card.py. Writes results/twice_<run>_<first step>_<checkpoint>.npz (token positions of the trainer) or served_... (positions of
the sampler, as anybody would run the model): lp, one number per token in the order of the texts; many, step, prompt, place per response."""

import os
import time

import numpy as np
from gradients import logprobs
from store import Store


def tokens(s: Store, run: str, first: int, at: tuple[int, ...], how: str = "twice") -> float:
    """Token passes that are still to be done"""
    t = s.texts(run, first)
    return float(t["say_n"].sum() + t["ask_n"].sum()) * sum(not name(s, run, first, c, how).exists() for c in at)


def name(s: Store, run: str, first: int, c: int, how: str = "twice"):
    return s.out / f"{how}_{run}_{first}_{c}.npz"


def packs(t: dict, k: int, room: int) -> list[list[int]]:
    """The responses to prompt k, as many at a time as the card holds"""
    out = [[]]
    for i in np.flatnonzero(t["asked"] == k):
        if out[-1] and len(t["asks"][k]) + sum(len(t["says"][j]) for j in [*out[-1], i]) > room:
            out.append([])
        out[-1].append(int(i))
    return out


def twice(s: Store, run: str, first: int, *at: int, how: str = "twice") -> float:
    """at: the checkpoints. -> token passes a second"""
    t, done, begin = s.texts(run, first), 0.0, time.time()
    for c in at:
        if name(s, run, first, c, how).exists():
            continue
        s.put_on(run, c, c, 0.0)
        found = [None] * len(t["says"])
        for k, ask in enumerate(t["asks"]):
            for some in packs(t, k, int(2.5 * s.plan["room"])):  # without a way back a group may be larger
                for i, (lp, _) in zip(some, logprobs(s.net, ask, [t["says"][i] for i in some])):
                    found[i] = lp.float().cpu().numpy()
                done += len(ask) + sum(len(t["says"][i]) for i in some)
        x = np.concatenate(found)
        gap = np.abs(x - np.concatenate([y.numpy() for y in t["knowns"]])).mean()
        rest = dict(many=t["say_n"], step=t["step"], prompt=t["prompt"], place=t["place"], turn=np.array(s.net.turn))
        np.savez_compressed(s.out / "half.npz", lp=x, **rest)
        os.replace(s.out / "half.npz", name(s, run, first, c, how))
        s.say(
            f"{how}: run {run}, {len(found)} responses from step {first} on, seen by checkpoint {c}: distance of a log-probability from"
            f" the sampler's {gap:.4f}, {done / (time.time() - begin):.0f} token passes a second"
        )
    return done / (time.time() - begin)
