"""The gradient of every single response, sum_t w_t log p(token t), on both halves A and B of every adapter matrix, without a backward
pass for each of them alone. And the log-probabilities of responses, which need the forward pass only.

A module. The responses to one prompt share the forward pass over the prompt. On the way back all response tokens of the group go
through a layer together (every token belongs to one response), the prompt goes once for each response, because each response pushes on
the prompt in its own way. Exact: tests/test_gradients.py compares with the backward pass of the library transformers."""

from collections.abc import Callable

import numpy as np
import torch
from olmo import MODULES, Net, Shape, after, attend, before, chances
from torch import Tensor
from torch.autograd import grad

Weigh = Callable[[int, int, Tensor], Tensor]  # (response, first token, log-probabilities) -> weights of these tokens


def places(shape: Shape, rank: int, part: int, seed: int = 0) -> dict[tuple[int, str, str], np.ndarray]:
    """Which numbers of each matrix are kept: one of `part`, drawn once and for all. The same for all runs, so that everything can be
    compared later."""
    out = {}
    for n in range(shape.layers):
        for m, module in enumerate(MODULES):
            for side, wide in zip("AB", shape.sizes(module)):
                some = np.random.default_rng([seed, n, m, "AB".index(side)]).choice(wide * rank, wide * rank // part, replace=False)
                out[n, module, side] = np.sort(some)
    return out


class Kept:
    """The kept numbers of the gradients of a few responses, [responses, numbers]. places = None keeps everything, in the order of the
    trainer's flat gradient: layer, matrix, A before B, row by row."""

    def __init__(self, net: Net, many: int, places: dict[tuple[int, str, str], np.ndarray] | None) -> None:
        self.net, self.at, self.where, end = net, {}, {}, 0
        for n, side in enumerate(net.side):
            for module in MODULES:
                for name, w in zip("AB", side[module]):
                    key = n, module, name
                    self.where[key] = None if places is None else torch.from_numpy(places[key]).to(net.device)
                    size = w.numel() if places is None else len(places[key])
                    self.at[key], end = slice(end, end + size), end + size
        self.rows = torch.zeros(many, end, device=net.device)

    @torch.no_grad()  # else the rows would hold on to the graph of every layer
    def put(self, i: int, n: int, module: str, x: Tensor, d: Tensor) -> None:
        """x: what went into the matrix, d: the slope of the goal at its output, token by token. Adds to response i."""
        A, B = (w.float() for w in self.net.side[n][module])
        x, d = x.float(), d.float()
        for name, g in (("A", (d @ B).T @ x), ("B", d.T @ (x @ A.T))):
            key = n, module, name
            self.rows[i, self.at[key]] += g.flatten() if self.where[key] is None else g.flatten()[self.where[key]]


def lay(net: Net, ask: Tensor, says: list[Tensor]) -> tuple[Tensor, Tensor, list[tuple[int, int]]]:
    """(tokens in one row, their places, first and last token of every response, counted from the end of the prompt)"""
    ends = np.cumsum([0] + [len(s) for s in says]).tolist()
    at = torch.cat([torch.arange(len(ask))] + [torch.arange(len(ask), len(ask) + len(s)) for s in says])
    return torch.cat([ask, *says]), at.to(net.device), list(zip(ends[:-1], ends[1:]))


@torch.no_grad()
def forwards(net: Net, ask: Tensor, says: list[Tensor], keep: bool = True) -> tuple[Tensor, list[Tensor]]:
    """(the stream after the last layer, the stream before every layer)"""
    words, at, spans = lay(net, ask, says)
    x, seen, p = net.embed[words.to(net.embed.device)].to(net.device).float(), [], len(ask)
    for n in range(net.shape.layers):
        if keep:
            seen.append(x)
        q, k, v = before(net, n, x, at)[0]
        rows = [attend(net, n, *(torch.cat([z[:p], z[p + a : p + b]]) for z in (q, k, v))) for a, b in spans]
        x = after(net, n, x, torch.cat([rows[0][:p]] + [r[p:] for r in rows]))[0]
    return x, seen


def starts(p: int, a: int, b: int) -> list[int]:
    """The rows whose state predicts the tokens of the response a..b: the last token of the prompt, then its own tokens but the last."""
    return [p - 1, *range(p + a, p + b - 1)]


@torch.no_grad()
def logprobs(net: Net, ask: Tensor, says: list[Tensor], piece: int = 512) -> list[tuple[Tensor, Tensor]]:
    """For every response the log-probabilities of its tokens and the entropy at each. Forward pass only."""
    x, _ = forwards(net, ask, says, keep=False)
    out = []
    for s, (a, b) in zip(says, lay(net, ask, says)[2]):
        z = x[starts(len(ask), a, b)]
        some = [chances(net, z[i : i + piece], s[i : i + piece].to(net.device)) for i in range(0, len(s), piece)]
        out.append((torch.cat([logp for logp, _ in some]), torch.cat([wide for _, wide in some])))
    return out


def gradients(net: Net, ask: Tensor, says: list[Tensor], weigh: Weigh, kept: Kept, piece: int = 512) -> list[tuple[Tensor, Tensor]]:
    """Fills kept.rows[i] for every response i; gives back log-probabilities and entropies as `logprobs` does."""
    x, seen = forwards(net, ask, says)
    p, (_, at, spans) = len(ask), lay(net, ask, says)
    # slopes at the response tokens, and at the prompt for every response
    ours, asks, out = torch.zeros_like(x[p:]), torch.zeros(len(says), p, x.shape[1], dtype=x.dtype, device=x.device), []
    for i, (s, (a, b)) in enumerate(zip(says, spans)):
        rows, some = torch.tensor(starts(p, a, b), device=x.device), []
        for j in range(0, len(s), piece):
            z = x[rows[j : j + piece]].requires_grad_()
            logp, wide = chances(net, z, s[j : j + piece].to(net.device))
            (g,) = grad((logp * weigh(i, j, logp.detach())).sum(), z)
            ours[rows[j : j + piece][1 if j == 0 else 0 :] - p] = g[1 if j == 0 else 0 :]
            if j == 0:
                asks[i, p - 1] = g[0]
            some.append((logp.detach(), wide))
        out.append((torch.cat([logp for logp, _ in some]), torch.cat([wide for _, wide in some])))
    for n in range(net.shape.layers - 1, -1, -1):
        ours, asks = back(net, n, seen.pop(), at, p, spans, ours, asks, kept)
    return out


def leaf(*x: Tensor) -> list[Tensor]:
    return [z.detach().requires_grad_() for z in x]


def back(
    net: Net, n: int, x: Tensor, at: Tensor, p: int, spans: list[tuple[int, int]], ours: Tensor, asks: Tensor, kept: Kept
) -> tuple[Tensor, Tensor]:
    """One layer backwards: from the slopes after the layer to those before it."""
    low, high, many = list(MODULES[:3]), list(MODULES[3:]), len(spans)
    xp, xr = leaf(x[:p], x[p:])
    qp, lowp = before(net, n, xp, at[:p])
    qr, lowr = before(net, n, xr, at[p:])
    shared, own = leaf(*qp), [leaf(*(z[a:b] for z in qr)) for a, b in spans]  # queries, keys, values: of the prompt, of every response
    rows = []
    for i in range(many):
        rows.append(attend(net, n, *(torch.cat([z, y]) for z, y in zip(shared, own[i]))))
    yp, yr = leaf(rows[0][:p], torch.cat([r[p:] for r in rows]))
    topp, highp, intop = after(net, n, xp, yp)
    topr, highr, intor = after(net, n, xr, yr)

    gx, gy, *d = grad(topr, [xr, yr, *(highr[m] for m in high)], ours)
    for m, slope in zip(high, d):
        for i, (a, b) in enumerate(spans):
            kept.put(i, n, m, intor[m][a:b], slope[a:b])
    del topr, highr, intor, d
    down, new = [], torch.zeros_like(asks)
    for i, (a, b) in enumerate(spans):
        more = i < many - 1
        ax, ay, *d = grad(topp, [xp, yp, *(highp[m] for m in high)], asks[i], retain_graph=more)
        for m, slope in zip(high, d):
            kept.put(i, n, m, intop[m], slope)
        g = grad(rows[i], [*shared, *own[i]], torch.cat([ay, gy[a:b]]))
        rows[i] = None
        down.append(g[3:])
        bx, *d = grad(qp, [xp, *(lowp[m] for m in low)], g[:3], retain_graph=more)
        for m, slope in zip(low, d):
            kept.put(i, n, m, xp, slope)
        new[i] = ax + bx
    bx, *d = grad(qr, [xr, *(lowr[m] for m in low)], [torch.cat(z) for z in zip(*down)])
    for m, slope in zip(low, d):
        for i, (a, b) in enumerate(spans):
            kept.put(i, n, m, xr[a:b], slope[a:b])
    return gx + bx, new
