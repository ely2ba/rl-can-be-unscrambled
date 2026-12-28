"""From the kept gradient numbers of the responses between two checkpoints to small tables: products of the responses with each other
and with the measured change of the adapter. From these tables the joint fit of the paper is solved (checks/one_pass_gradients.py).

A module of card.py. The change between the checkpoints after A and after B updates is, number by number (index k),
    change_k = sum over responses i of  a_i * g_ik * load_ik + rest
    load_ik  = 1 / N * sum over the updates s from i's own on, A < s <= B, of  rate_s * .1 * .9^(s - s_i) / (1 - .9^s) / (sqrt(v_sk) + 1e-8)
with a_i the unknown reward minus the prompt's mean, N all tokens of the step that the trainer divides by, and v Adam's second moment.
v is not public, but its size is: the trainer's log gives the length of every step's gradient. How it is spread over the numbers is taken
from the responses themselves (their squares, after the mean of the prompt is taken off: only differences between the responses to one
prompt can enter the gradient). No reward is needed for any of this.
What was used before A and still arrives: with the checkpoint 10 updates before A, change - f * (the change before) is free of everything
older than that checkpoint (f_k = what is left of the momentum)."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

FIRST, SECOND, SMALL = 0.9, 0.999, 1e-8  # Adam's constants


@dataclass
class Batch:
    """The responses of the updates between two checkpoints. rows: kept numbers, 16 bits (bfloat16, seen as whole numbers), one array or
    .npy file per prompt"""

    rows: list[np.ndarray | Path]
    step: np.ndarray  # number of updates before the one that used it
    prompt: np.ndarray  # 4 x step + 0..3
    tokens: dict[int, int]  # step -> tokens of the whole batch
    # [2, numbers]: the pull to the start model in one usual step, by both formulas (between.pull)
    pull: np.ndarray | None = None

    def part(self, a: int, b: int, device: torch.device) -> Tensor:
        # copied one by one: a mapped file stays open as long as it is used, and there can be a thousand
        x = np.concatenate([np.array(opened(r)[:, a:b]) for r in self.rows])
        return torch.from_numpy(x.view(np.int16)).view(torch.bfloat16).to(device, torch.float32)


def opened(r: np.ndarray | Path) -> np.ndarray:
    return np.load(r, mmap_mode="r") if isinstance(r, Path) else r


@dataclass
class Clock:
    """What the trainer's public log says about every update s = 1, 2, ...: learning rate and length of the gradient before clipping.
    scale: kept numbers / all numbers; limit: the length to which longer gradients were cut"""

    rate: np.ndarray
    length: np.ndarray
    scale: float
    limit: float = 1.0

    def __post_init__(self) -> None:
        # length 0, no gradient: every prompt had equal rewards
        self.cut = np.where(self.length > 0, np.minimum(1.0, self.limit / np.maximum(self.length, 1e-300)), 0.0)
        self.power = (self.length * self.cut) ** 2 * self.scale  # squared length of the kept numbers of the gradient that Adam got


def spread(g: Tensor, prompt: Tensor) -> Tensor:
    """Squares after the prompt's mean is taken off, summed over the responses. [numbers]"""
    out = torch.zeros_like(g[0])
    for p in torch.unique(prompt):
        x = g[prompt == p]
        out += (x - x.mean(0)).square().sum(0) if len(x) > 1 else 0
    return out


def grid(x: Tensor) -> Tensor:
    """Distance of neighbouring 16-bit numbers (8 significant bits) at x"""
    return torch.where(x == 0, 0.0, torch.exp2(torch.floor(torch.log2(x.abs().clamp(min=1e-30))) - 7))


def loads(
    c: Clock, a: int, b: int, share: dict[int, Tensor], usual: Tensor, three: bool = True
) -> tuple[dict[int, Tensor], dict[int, Tensor], Tensor]:
    """({step: load of a response of this step on the change}, {step before A: the same, minus f x its load on the change before}, f).
    share[step]: that step's part of the squared gradient that falls on each number; usual: for all others"""
    low, speed = max(2 * a - b, 0), {}
    v = sum((1 - SECOND) * SECOND ** (low - s) * c.power[s] for s in range(1, low + 1)) * usual
    for s in range(low + 1, b + 1):
        v = SECOND * v + (1 - SECOND) * c.power[s] * share.get(s - 1, usual)
        speed[s] = c.rate[s] * (1 - FIRST) / (1 - FIRST**s) / (torch.sqrt(v / (1 - SECOND**s)) + SMALL)

    def reach(e: int, lo: int, hi: int) -> Tensor:
        return sum((FIRST ** (s - e - 1) * speed[s] for s in range(max(e, lo) + 1, hi + 1)), torch.zeros_like(usual))

    left = reach(0, a, b) / reach(0, low, a).clamp(min=1e-300) if a > low and three else 0 * usual
    return (
        {e: c.cut[e + 1] * reach(e, a, b) for e in range(a, b)},
        {e: c.cut[e + 1] * (reach(e, a, b) - left * reach(e, low, a)) for e in range(low, a)},
        left,
    )


class Interval:
    """own: responses of the updates A + 1 .. B. saves: checkpoint -> kept numbers of the adapter; needs A and B, better also A - (B - A)"""

    def __init__(
        self, a: int, b: int, own: Batch, saves: dict[int, np.ndarray], clock: Clock, device: torch.device, chunk: int = 2**18
    ) -> None:
        self.a, self.b, self.own, self.saves, self.clock, self.device = a, b, own, saves, clock, device
        size = opened(own.rows[0]).shape[1]
        chunk = min(chunk, max(2**14, chunk * 1300 // len(own.step)))  # more responses, smaller pieces: the card holds the model, too
        self.chunks = [(i, min(i + chunk, size)) for i in range(0, size, chunk)]
        self.before = a - (b - a)
        self.three = self.before in saves
        # two more unknowns: the pull by both formulas. One should come out as 1, the other as 0
        self.prompt = own.prompt if own.pull is None else np.append(own.prompt, [-1 - 2 * a, -2 - 2 * a])
        self.total, self.noise, self.last = {}, 1.0, None
        for i, j in self.chunks:  # first look: how much push has every step in all
            for s, x in self.spreads(i, j).items():
                self.total[s] = self.total.get(s, 0.0) + float(x.double().sum())
        seen = push = 0.0
        for i, j in self.chunks:  # second look: how large is the change beside the sum of the squared pushes
            mine, y, q, _ = self.features(i, j)
            push += float(mine.square().sum(1).double().sum())
            on = mine.square().sum(0) > 0
            seen += float((y[0].double().square() - q.double())[on].sum())
        self.noise = max(seen, 1e-30) / max(push, 1e-300)

    def raw(self, i: int, j: int) -> Tensor:
        """The stored numbers i..j of the responses; the last piece stays at hand"""
        if self.last is None or self.last[0] != i:
            self.last = i, self.own.part(i, j, self.device)
        return self.last[1]

    def spreads(self, i: int, j: int) -> dict[int, Tensor]:
        g, step, prompt = self.raw(i, j), torch.from_numpy(self.own.step), torch.from_numpy(self.own.prompt)
        return {int(s): spread(g[step.numpy() == int(s)], prompt[step == s]) for s in torch.unique(step)}

    def loads(self, i: int, j: int) -> tuple[dict[int, Tensor], dict[int, Tensor], Tensor]:
        # how the squared length of a step's gradient is spread over the numbers
        share = {s: x / self.total[s] for s, x in self.spreads(i, j).items() if self.total[s] > 0}
        return loads(self.clock, self.a, self.b, share, sum(share.values()) / len(share), self.three)

    def features(self, i: int, j: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """For the kept numbers i..j: (pushes of the responses, [change without the momentum of old steps, change], square of the rounding
        error, f)"""
        own, older, left = self.loads(i, j)
        mine = self.raw(i, j).clone()
        for e in np.unique(self.own.step):
            mine[self.own.step == e] *= own[int(e)] / self.own.tokens[int(e)]
        if self.own.pull is not None:
            pull = torch.from_numpy(self.own.pull[:, i:j]).to(self.device)
            mine = torch.cat([mine, pull * sum([*own.values(), *older.values()])])
        w = {
            s: torch.from_numpy(self.saves[s][i:j]).to(self.device) if s in self.saves else torch.zeros(j - i, device=self.device)
            for s in (self.before, self.a, self.b)
        }
        q = (grid(w[self.b]).square() + ((1 + left) * grid(w[self.a])).square() + (left * grid(w[self.before])).square()) / 12
        plain = w[self.b] - w[self.a]
        return mine, torch.stack([plain - left * (w[self.a] - w[self.before]), plain]), q, left

    def pieces(self, foreign: list[tuple[np.ndarray, np.ndarray]] = ()) -> Iterator[tuple[int, int, Tensor, Tensor]]:
        """Everything multiplied by the root of its weight: one over (half the expected square of the change + rounding error).
        foreign: (change, change before) of other intervals, a test in which nothing can be found"""
        for i, j in self.chunks:
            own, y, q, left = self.features(i, j)
            more = [torch.from_numpy(x[i:j]).to(self.device) - left * torch.from_numpy(z[i:j]).to(self.device) for x, z in foreign]
            size = own.square().sum(0) * self.noise
            w = torch.where(size + q > 0, 1 / (0.5 * size + q + 1e-30), 0.0).sqrt()
            yield i, j, own * w, torch.stack([y[0], y[1], *more]) * w


def lengths(g: Tensor) -> Tensor:
    return g.diagonal().clamp(min=1e-200).sqrt()


def pack(g: Tensor) -> tuple[np.ndarray, np.ndarray]:
    """A symmetric table as (diagonal, cosines below the diagonal in 16 bits): 0.4 MB for 640 responses"""
    d = lengths(g)
    i, j = np.tril_indices(len(g), -1)
    return (d**2).cpu().numpy(), (g / d[:, None] / d).cpu().numpy()[i, j].astype(np.float16)


def tables(x: Interval, upper: np.ndarray, foreign: list[tuple[np.ndarray, np.ndarray]] = ()) -> dict[str, np.ndarray]:
    """upper[k]: does the kept number k belong to the upper half of the layers? Products are sums over all kept numbers.
    G      products of the responses' pushes with each other, lower triangle, 32 bits
    r      their products with the changes: without old momentum, plain, and the foreign ones
    yy     products of the changes with each other
    U_d, U, U_r   the same from the upper half of the layers alone, where no slope runs away; as `pack` stores it
    raw_d, raw    products of the gradients themselves, without Adam's division and without weights"""
    n, m, dev = len(x.prompt), len(x.own.step), x.device
    zero = lambda *s: torch.zeros(*s, dtype=torch.float64, device=dev)
    r, yy, raw = zero(n, 2 + len(foreign)), zero(2 + len(foreign), 2 + len(foreign)), zero(m, m)
    G, high, high_r = zero(n, n), zero(n, n), zero(n, 2)
    for i, j, own, y in x.pieces(foreign):
        r, yy, k = r + own @ y.T, yy + y @ y.T, torch.from_numpy(upper[i:j]).to(dev)
        above, below = own[:, k], own[:, ~k]
        high, G = high + above @ above.T, G + below @ below.T
        high_r += above @ y[:2, k].T
        g = x.raw(i, j)
        raw = raw + g @ g.T
    G += high
    out = dict(r=r.cpu().numpy(), yy=yy.cpu().numpy(), own_prompt=x.prompt, U_r=high_r.cpu().numpy())
    out["U_d"], out["U"] = pack(high)
    out["G"] = G.cpu().numpy()[np.tril_indices(n)].astype(np.float32)
    out["raw_d"], out["raw"] = pack(raw)
    return out
