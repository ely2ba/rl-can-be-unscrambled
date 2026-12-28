"""OLMo 3 in plain torch, cut into the three pieces that a backward pass for single responses needs: before() the attention, attend(),
after() the attention.

A module. Everything follows the Olmo3 of the library transformers number by number (norms in 32 bits, matrices in the type of the
weights), with one difference: the stream that runs through all layers is summed up in 32 bits. In 16 bits the slope at single tokens
blew up: one of ten checked responses had a cosine of -0.02 with the trainer's published gradient. With the sum in 32 bits it has 0.93,
at the same speed. `turn` says which positions the layers use:
    "mixed"   stretched positions (YaRN) only in the 16 layers with full attention, as OLMo 3 was trained and as vLLM samples
    "yarn"    stretched positions in all 64 layers, as versions 5.0 to 5.12 of transformers do by mistake; a trainer with such a version
              takes its gradients there
    "plain"   no layer stretched; "yarn16", "mixed16": the same as without 16, but the speeds of the rotation rounded to 16 bits. These
              three are only tried if neither of the first two gives the numbers of the log (card.py)
A text is one prompt with several responses. Rows of a tensor are tokens; there is no batch dimension."""

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor
from torch.nn.functional import linear, scaled_dot_product_attention, silu

# also the order of the trainer's flat gradient
MODULES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
NORMS = ("self_attn.q_norm", "self_attn.k_norm", "post_attention_layernorm", "post_feedforward_layernorm")


@dataclass
class Shape:
    """The numbers of config.json that matter."""

    layers: int = 64
    width: int = 5120
    heads: int = 40
    pairs: int = 8  # key and value heads
    middle: int = 27648
    words: int = 100278
    window: int = 4096
    eps: float = 1e-6
    theta: float = 500000.0
    factor: float = 8.0
    stretch: float = 1.2079441541679836
    fast: float = 32.0
    slow: float = 1.0
    old: int = 8192
    full: list[bool] = field(default_factory=lambda: [n % 4 == 3 for n in range(64)])

    @classmethod
    def of(cls, c: dict) -> "Shape":
        r = c.get("rope_scaling") or c["rope_parameters"]
        return cls(
            c["num_hidden_layers"],
            c["hidden_size"],
            c["num_attention_heads"],
            c["num_key_value_heads"],
            c["intermediate_size"],
            c["vocab_size"],
            c["sliding_window"],
            c["rms_norm_eps"],
            c.get("rope_theta") or r["rope_theta"],
            r["factor"],
            r["attention_factor"],
            r["beta_fast"],
            r["beta_slow"],
            r["original_max_position_embeddings"],
            [k == "full_attention" for k in c["layer_types"]],
        )

    def sizes(self, module: str) -> tuple[int, int]:
        """(numbers in, numbers out) of a matrix"""
        d, kv, m = self.width, self.width // self.heads * self.pairs, self.middle
        return {
            "q_proj": (d, d),
            "k_proj": (d, kv),
            "v_proj": (d, kv),
            "o_proj": (d, d),
            "gate_proj": (d, m),
            "up_proj": (d, m),
            "down_proj": (m, d),
        }[module.split(".")[1]]


@dataclass
class Net:
    """layer[n][name]: the frozen weights; side[n][module] = (A, B): the adapter"""

    shape: Shape
    layer: list[dict[str, Tensor]]
    embed: Tensor
    norm: Tensor
    head: Tensor
    side: list[dict[str, tuple[Tensor, Tensor]]]
    turn: str = "mixed"

    @property
    def device(self) -> torch.device:
        return self.head.device


def rms(x: Tensor, w: Tensor, eps: float) -> Tensor:
    """in 32 bits, and it stays there"""
    y = x.float()
    return w * (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps))


def speeds(s: Shape, stretched: bool) -> tuple[Tensor, float]:
    """(angle per place for every pair of numbers, factor on sine and cosine)"""
    head = s.width // s.heads
    plain = 1.0 / (s.theta ** (torch.arange(0, head, 2, dtype=torch.int64).float() / head))
    if not stretched:
        return plain, 1.0
    place = lambda turns: head * math.log(s.old / (turns * 2 * math.pi)) / (2 * math.log(s.theta))
    low, high = max(math.floor(place(s.fast)), 0), min(math.ceil(place(s.slow)), head - 1)
    ramp = torch.clamp((torch.arange(head // 2).float() - low) / (high - low if high != low else 0.001), 0, 1)
    return plain / s.factor * ramp + plain * (1 - ramp), s.stretch


def turned(net: Net, n: int, x: Tensor, at: Tensor) -> Tensor:
    """x: [tokens, heads, numbers of a head], turned by the places `at`"""
    speed, factor = speeds(net.shape, net.turn != "plain" and net.shape.full[n] or net.turn.startswith("yarn"))
    if net.turn.endswith("16"):
        speed = speed.to(torch.bfloat16).float()
    angle = at.float()[:, None] * speed.to(x.device)
    cos, sin = (torch.cat([f(angle)] * 2, -1).mul(factor).to(x.dtype)[:, None] for f in (torch.cos, torch.sin))
    half = x.shape[-1] // 2
    return x * cos + torch.cat([-x[..., half:], x[..., :half]], -1) * sin


def through(net: Net, n: int, module: str, x: Tensor) -> Tensor:
    """x times the matrix with its adapter"""
    (A, B), W = net.side[n][module], net.layer[n][module]
    x = x.to(W.dtype)
    return linear(x, W) + linear(linear(x, A.to(x.dtype)), B.to(x.dtype))


def before(net: Net, n: int, x: Tensor, at: Tensor) -> tuple[tuple[Tensor, Tensor, Tensor], dict[str, Tensor]]:
    """(queries, keys, values), each [tokens, heads, numbers], and the outputs of the three matrices"""
    s, w = net.shape, net.layer[n]
    head = s.width // s.heads
    out = {m: through(net, n, m, x) for m in MODULES[:3]}
    q = rms(out[MODULES[0]], w["self_attn.q_norm"], s.eps).view(len(x), s.heads, head)
    k = rms(out[MODULES[1]], w["self_attn.k_norm"], s.eps).view(len(x), s.pairs, head)
    return (turned(net, n, q, at), turned(net, n, k, at), out[MODULES[2]].view(len(x), s.pairs, head)), out


def attend(net: Net, n: int, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """One row of tokens, each sees itself and what stands before it (in the sliding layers only the last `window` tokens).
    [tokens, width]"""
    s, long, q, k = net.shape, len(q), q.to(v.dtype), k.to(v.dtype)
    k, v = (z.repeat_interleave(s.heads // s.pairs, 1) for z in (k, v))
    q, k, v = (z.transpose(0, 1)[None] for z in (q, k, v))
    if s.full[n] or long <= s.window:
        y = scaled_dot_product_attention(q, k, v, is_causal=True)
    else:
        at = torch.arange(long, device=q.device)
        y = scaled_dot_product_attention(q, k, v, attn_mask=((at[:, None] >= at) & (at[:, None] - at < s.window))[None, None])
    return y[0].transpose(0, 1).reshape(long, s.width)


def after(net: Net, n: int, x: Tensor, y: Tensor) -> tuple[Tensor, dict[str, Tensor], dict[str, Tensor]]:
    """x: the stream before the layer, y: what attention gave.
    -> (the stream after the layer, outputs of the four matrices, their inputs)"""
    s, w = net.shape, net.layer[n]
    o, gate, up, down = MODULES[3:]
    out, into = {o: through(net, n, o, y)}, {o: y}
    half = x + rms(out[o], w["post_attention_layernorm"], s.eps)
    into[gate] = into[up] = half
    out[gate], out[up] = through(net, n, gate, half), through(net, n, up, half)
    into[down] = silu(out[gate]) * out[up]
    out[down] = through(net, n, down, into[down])
    return half + rms(out[down], w["post_feedforward_layernorm"], s.eps), out, into


def chances(net: Net, z: Tensor, goal: Tensor) -> tuple[Tensor, Tensor]:
    """log-probability of the tokens `goal` after the states z of the last layer, and the entropy of the distribution there"""
    logp = linear(rms(z, net.norm, net.shape.eps).to(net.head.dtype), net.head).float().log_softmax(-1)
    return logp.gather(1, goal[:, None])[:, 0], -(logp.detach().exp() * logp.detach()).sum(-1)
