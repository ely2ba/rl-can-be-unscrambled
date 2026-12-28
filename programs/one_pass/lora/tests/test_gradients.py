"""Our gradient of every single response against transformers' own backward pass, in 32 bits; and the published projection.

python -m pytest -q tests        (needs torch, transformers 5.2, pytest; no graphics card, a few minutes)"""

from copy import deepcopy

import numpy as np
import pytest
import torch
from tiny import adapter, config, ours, theirs

from gradients import Kept, gradients, logprobs, places
from olmo import Net
from projection import KEPT, dice, project, signs, walsh
from projection import places as published_places


def reference(model, side, ask, say, weight):
    """{(layer, matrix, half): gradient} for one response alone, by an independent program: the adapter is merged, the slope of the merged
    matrix is multiplied out."""
    m = deepcopy(model)
    for one, s in zip(m.model.layers, side):
        for name, (A, B) in s.items():
            w = one.get_submodule(name).weight
            w.data += B @ A
            w.requires_grad_()
    lp = m(torch.cat([ask, say])[None]).logits[0].log_softmax(-1)[len(ask) - 1 : -1].gather(1, say[:, None])[:, 0]
    (lp * weight).sum().backward()
    out = {}
    for n, (one, s) in enumerate(zip(m.model.layers, side)):
        for name, (A, B) in s.items():
            G = one.get_submodule(name).weight.grad
            out[n, name, "A"], out[n, name, "B"] = B.T @ G, G @ A.T
    return lp.detach(), out


def texts(seed, ask, says):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(2, 97, (ask,), generator=g), [torch.randint(2, 97, (k,), generator=g) for k in says], g


@pytest.mark.parametrize("window", [4096, 16])
def test_single_gradients_equal_transformers(window):
    c = config(window=window)
    model, side = theirs(c), adapter(c)
    ask, says, g = texts(3, 23, (12, 1, 31, 7))
    weight = [torch.rand(len(s), generator=g) * 2 for s in says]
    net = ours(model, c, side)
    kept = Kept(net, len(says), None)
    got = gradients(net, ask, says, lambda i, j, lp: weight[i][j : j + len(lp)], kept, piece=5)
    for i, s in enumerate(says):
        lp, want = reference(model, side, ask, s, weight[i])
        assert (got[i][0] - lp).abs().max() < 1e-4
        for key, at in kept.at.items():
            w = want[key].flatten()
            assert (kept.rows[i, at] - w).norm() < 1e-3 * w.norm() + 1e-7, (i, key)
    for (a, _), (b, _) in zip(got, logprobs(net, ask, says)):
        assert (a - b).abs().max() < 1e-5


def test_kept_numbers_are_a_fixed_part():
    c = config()
    model, side = theirs(c), adapter(c)
    ask, says, _ = texts(4, 9, (6, 11))
    net = ours(model, c, side)
    p = places(net.shape, 8, 4)
    one = lambda i, j, lp: torch.ones_like(lp)
    every, some = Kept(net, 2, None), Kept(net, 2, p)
    gradients(net, ask, says, one, every), gradients(net, ask, says, one, some)
    for key, at in some.at.items():
        assert torch.equal(every.rows[:, every.at[key]][:, torch.from_numpy(p[key])], some.rows[:, at])
    assert some.rows.shape[1] == every.rows.shape[1] // 4


def test_the_two_kinds_of_positions():
    """they differ in the sliding layers only"""
    c = config()
    model, side = theirs(c), adapter(c)
    ask, says, _ = texts(5, 9, (8,))
    a, b = (logprobs(ours(model, c, side, t), ask, says)[0][0] for t in ("yarn", "mixed"))
    assert (a - b).abs().max() > 1e-4
    full = dict(c, layer_types=["full_attention"] * 4)
    a, b = (logprobs(ours(model, full, side, t), ask, says)[0][0] for t in ("yarn", "mixed"))
    assert torch.equal(a, b)


def test_in_sixteen_bits():
    """The way it runs on the card: weights and slopes in 16 bits, norms and the sum over the layers in 32"""
    c = config()
    model, side = theirs(c), adapter(c)
    ask, says, _ = texts(6, 20, (15, 9, 22))
    full, h = ours(model, c, side), torch.bfloat16
    layers = [{m: w if "norm" in m else w.to(h) for m, w in one.items()} for one in full.layer]
    low = [{m: (A.to(h), B.to(h)) for m, (A, B) in one.items()} for one in full.side]
    half = Net(full.shape, layers, full.embed.to(h), full.norm, full.head.to(h), low, "yarn")
    a, b = Kept(full, 3, None), Kept(half, 3, None)
    for net, kept in ((full, a), (half, b)):
        gradients(net, ask, says, lambda i, j, lp: torch.ones_like(lp), kept)
    assert torch.cosine_similarity(a.rows, b.rows).min() > 0.99


def test_walsh_against_the_matrix():
    n = 64
    H = torch.tensor([[(-1.0) ** bin(i & j).count("1") for j in range(n)] for i in range(n)])
    x = torch.randn(n, generator=torch.Generator().manual_seed(0))
    assert (walsh(x.clone()) - H @ x).abs().max() < 1e-4


def test_products_survive_the_projection():
    n, k, g = 2**14, 2**11, torch.Generator().manual_seed(1)
    s, at = torch.from_numpy(signs(n)), torch.from_numpy(dice(1).choice(n, k, replace=False))
    x = torch.randn(n, generator=g)
    y = 0.6 * x + 0.8 * torch.randn(n, generator=g)
    a, b = project(x.clone(), s, at, k), project(y.clone(), s, at, k)
    assert abs(torch.cosine_similarity(a, b, 0) - torch.cosine_similarity(x, y, 0)) < 4 / k**0.5


@pytest.mark.skip(reason="needs 2 GB of memory for a minute")
def test_checksum_of_the_places():
    assert len(np.unique(published_places())) == KEPT
