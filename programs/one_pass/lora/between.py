"""One stretch between two checkpoints: the gradients of all its responses, kept on the disk prompt by prompt, and the small tables made
from them.

A module of card.py (job "interval"). Writes disk/kept/<run>_<first>_<place>/<prompt>.npy (kept numbers of the gradients, about 5 GB for 636
responses) and results/table_<run>_<first>_<last>_<place>.npz."""

import os
import time

import numpy as np
import torch
from gradients import Kept, gradients, logprobs
from store import Store
from tables import Interval, tables
from torch import Tensor


class TimeIsUp(Exception):
    pass


TOP = 3.0  # tokens whose probability is more than 3 times the sampler's get no loss: the trainer's setting


def passes(t: dict, k: int, pulled: bool) -> float:
    """Token passes for the responses to prompt k: the prompt twice forwards and once backwards for each response, every response token
    three times. The pull: the first response once forwards, then twice all the way"""
    who = np.flatnonzero(t["asked"] == k)
    says, ask = float(t["say_n"][who].sum()), float(t["ask_n"][k])
    return 3 * says + (2 + len(who)) * ask + (7 * (ask + float(t["say_n"][who[0]])) if pulled else 0)


def pulled(s: Store, run: str, k: int) -> bool:
    every = s.plan["pull"].get(run, (0, 0))[1]
    return every > 0 and k % every == 0


def cost(s: Store, run: str, first: int, last: int, place: str) -> float:
    """What is on the disk already costs nothing"""
    t, folder = s.texts(run, first), s.folder(run, first, place)
    return sum(passes(t, k, pulled(s, run, k)) for k in range(len(t["asks"])) if not (folder / f"{k}.npy").exists())


def ratios(lp: Tensor, known: Tensor) -> Tensor:
    """What the trainer multiplies the loss of each token with: its probability over the sampler's"""
    r = torch.exp(lp - known.to(lp.device))
    return torch.where(r > TOP, 0.0, r)


def walk(s: Store, run: str, first: int, last: int, place: str) -> float:
    """All gradients. What is on the disk already is not computed again. -> token passes a second"""
    t, folder, begin, done, now = s.texts(run, first), s.folder(run, first, place), time.time(), 0.0, None
    for k, ask in enumerate(t["asks"]):
        if (folder / f"{k}.npy").exists():
            continue
        if time.time() > s.end:
            raise TimeIsUp
        who = np.flatnonzero(t["asked"] == k)
        here = {"start": 0.0, "end": 1.0, "line": (int(t["step"][who[0]]) - first) / (last - first)}[place]
        if here != now:
            s.put_on(run, first, last, here)
            now = here
        says = [t["says"][i] for i in who]
        rows = group(s, ask, says, [t["knowns"][i] for i in who])
        s.keep(folder, k, rows, **(dict(zip(("pull", "penalty"), pull(s, ask, says[0]))) if pulled(s, run, k) else {}))
        done += passes(t, k, pulled(s, run, k))
        if k % 5 == 0:
            most = f"at most {torch.cuda.max_memory_allocated() / 1e9:.1f} GB on the card" if s.device.type == "cuda" else ""
            speed = f"{done / (time.time() - begin):.0f} token passes a second"
            s.say(f"run {run}, updates {first} to {last}, {place}: prompt {k + 1} of {len(t['asks'])}, {speed}", most)
    return done / (time.time() - begin) if done else 0.0


def group(s: Store, ask: Tensor, says: list[Tensor], known: list[Tensor]) -> np.ndarray:
    """All responses to one prompt, as many at a time as the card holds -> the kept numbers of their gradients"""
    packs, rows = [[]], np.zeros((len(says), len(s.upper)), np.uint16)
    for i in sorted(range(len(says)), key=lambda i: len(says[i])):
        if packs[-1] and len(ask) + sum(len(says[j]) for j in [*packs[-1], i]) > s.plan["room"]:
            packs.append([])
        packs[-1].append(i)
    while packs:
        some, got = packs.pop(0), None
        try:
            kept = Kept(s.net, len(some), s.places)
            got = gradients(s.net, ask, [says[i] for i in some], lambda i, j, lp: ratios(lp, known[some[i]][j : j + len(lp)]), kept)
        except torch.OutOfMemoryError:
            if len(some) == 1:
                raise
        if got is None:  # only here, outside of the clause above, is the memory of the broken pass free
            torch.cuda.empty_cache()
            s.plan["room"] = min(s.plan["room"], int(0.8 * (len(ask) + sum(len(says[i]) for i in some))))
            s.say("too much at once; now at most", s.plan["room"], "tokens")
            packs[:0] = [some[: len(some) // 2], some[len(some) // 2 :]]
            continue
        rows[some] = kept.rows.to(torch.bfloat16).cpu().view(torch.int16).numpy().view(np.uint16)
    return rows


def pull(s: Store, ask: Tensor, say: Tensor) -> tuple[np.ndarray, np.ndarray]:
    """How the trainer's penalty for leaving the start model, beta x (e^d - d - 1) with d = log(p_start / p), pushes on one response:
    sum_t c_t grad log p_t. The trainer's library has had two ways: c = e^d - 1 (plain) and c = d (corrected).
    -> both rows; and (tokens, sum of the penalty without beta, sum of -d), to compare with the trainer's log. All responses are pulled
    alike, so a part of them tells the direction for all."""
    side, rows = s.net.side, []
    s.net.side = [{m: (0 * A[:1], 0 * B[:, :1]) for m, (A, B) in one.items()} for one in side]  # the start model: no adapter
    ((start, _),) = logprobs(s.net, ask, [say])
    s.net.side = side
    for c in (torch.expm1, torch.clone):
        kept = Kept(s.net, 1, s.places)
        ((now, _),) = gradients(s.net, ask, [say], lambda i, j, lp: c(start[j : j + len(lp)] - lp), kept)
        rows.append(kept.rows[0].cpu().numpy())
    d = start - now
    return np.array(rows), np.array([len(d), float((torch.expm1(d) - d).sum()), float(-d.sum())])


def settle(s: Store, run: str, a: int, b: int, place: str) -> None:
    """The tables of the stretch from checkpoint a to b, if its gradients are all there"""
    own = s.finished(run, a, place)
    if own is None:
        return
    if s.device.type == "cuda":
        torch.cuda.empty_cache()
    near = s.plan["saves"][run]
    saves, batch = {c: s.kept(run, c) for c in near}, own["batch"]
    # changes from before these responses existed
    foreign = [c for c in near if c + b - a in near and c + b - a <= a]
    change = lambda c: saves[c + b - a] - saves[c]
    pairs = [(change(c), change(c - b + a) if c - b + a in near else 0 * saves[c]) for c in foreign]
    out = tables(Interval(a, b, batch, saves, s.clock(run), s.device), s.upper, pairs)
    out |= dict(step=batch.step, prompt=batch.prompt, place=own["place"], foreign=np.array(foreign), turn=np.array(s.net.turn))
    out["tokens"] = np.array([batch.tokens.get(u, 0) for u in range(a, b)])
    if "penalty" in own:
        out["penalty"] = own["penalty"]
    np.savez_compressed(s.out / "half.npz", **out)
    os.replace(s.out / "half.npz", s.out / f"table_{run}_{a}_{b}_{place}.npz")
    s.say(f"tables of run {run}, updates {a} to {b}, {place}: {len(batch.step)} responses")
