"""Qwen3 in plain torch, with one large second half in every layer (Repair-32B) or with 128 experts (Repair-30B): log-probabilities only.

A module of passes.py. Follows the Qwen3 and Qwen3Moe of the library transformers number by number (tests/test_qwen.py). The matrices are
in 16 bits as saved, the stream through the layers and the norms in 32 bits."""

import torch
from torch import Tensor
from torch.nn.functional import linear, scaled_dot_product_attention, silu

ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")
KINDS = ("gate_proj", "up_proj", "down_proj")
PARTS = ("input_layernorm", *(f"self_attn.{k}" for k in ATTENTION), "post_attention_layernorm", *(f"mlp.{k}" for k in KINDS))


def names(layers: int) -> list[str]:
    inner = [f"model.layers.{n}.{p}.weight" for n in range(layers) for p in PARTS]
    return ["model.embed_tokens.weight", *inner, "model.norm.weight", "lm_head.weight"]


def rms(x: Tensor, w: Tensor, eps: float) -> Tensor:
    y = x.float()
    return w * (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps))


class Net:
    """w: name -> weight; c: config.json"""

    def __init__(self, w: dict[str, Tensor], c: dict) -> None:
        self.w, self.c, self.head = w, c, c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
        theta = c.get("rope_theta") or c["rope_parameters"]["rope_theta"]
        if c.get("rope_scaling") or c.get("use_sliding_window") or c.get("tie_word_embeddings") or c.get("attention_bias"):
            raise ValueError("this network has a part that is not written here")
        self.speed = 1.0 / (theta ** (torch.arange(0, self.head, 2, dtype=torch.int64).float() / self.head))

    def turned(self, x: Tensor) -> Tensor:
        """x: [heads, tokens, numbers], turned by the place of the token"""
        angle = torch.arange(x.shape[1], device=x.device).float()[:, None] * self.speed.to(x.device)
        cos, sin = (torch.cat([f(angle)] * 2, -1).to(x.dtype) for f in (torch.cos, torch.sin))
        half = x.shape[-1] // 2
        return x * cos + torch.cat([-x[..., half:], x[..., :half]], -1) * sin

    def second(self, n: int, y: Tensor) -> Tensor:
        """what the second half of layer n adds. y: the stream before it, after its norm, in 16 bits"""
        gate, up, down = (self.w[f"model.layers.{n}.mlp.{k}.weight"] for k in KINDS)
        return linear(silu(linear(y, gate)) * linear(y, up), down)

    @torch.no_grad()
    def chances(self, words: Tensor, first: int, part: int = 8192, heat: tuple[float, ...] = (1.0,)) -> Tensor:
        """log-probability of the tokens words[first:], each given all before it, at every temperature: [temperatures, tokens]"""
        c, eps, many = self.c, self.c["rms_norm_eps"], len(words)
        x = self.w["model.embed_tokens.weight"][words].float()
        for n in range(c["num_hidden_layers"]):
            w = lambda p: self.w[f"model.layers.{n}.{p}.weight"]
            y = rms(x, w("input_layernorm"), eps).to(w("self_attn.q_proj").dtype)
            q, k, v = (linear(y, w(f"self_attn.{m}_proj")).view(many, -1, self.head).transpose(0, 1) for m in "qkv")
            q, k = (self.turned(rms(z, w(f"self_attn.{m}_norm"), eps)).to(v.dtype) for z, m in ((q, "q"), (k, "k")))
            k, v = (z.repeat_interleave(len(q) // len(k), 0) for z in (k, v))
            y = scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0].transpose(0, 1).reshape(many, -1)
            x = x + linear(y, w("self_attn.o_proj"))
            del q, k, v, y
            for a in range(0, many, part):  # the wide middle of the second half only for some tokens at a time
                some = rms(x[a : a + part], w("post_attention_layernorm"), eps).to(w("self_attn.q_proj").dtype)
                x[a : a + part] += self.second(n, some)
        out, norm, head = [], self.w["model.norm.weight"], self.w["lm_head.weight"]
        for a in range(first - 1, many - 1, part // 4):
            b = min(a + part // 4, many - 1)
            z, goal = linear(rms(x[a:b], norm, eps).to(head.dtype), head).float(), words[a + 1 : b + 1, None]
            out.append(torch.stack([(z / h).log_softmax(-1).gather(1, goal)[:, 0] for h in heat]))
        return torch.cat(out, 1)


class Moe(Net):
    """The second half of every layer sends each token to a few of many small networks. w holds the experts of a layer as one tensor per
    matrix, [experts, out, in], under the name layers.<n>.<matrix>"""

    def __init__(self, w: dict[str, Tensor], c: dict) -> None:
        super().__init__(w, c)
        self.many = c.get("num_experts") or c["num_local_experts"]
        if c.get("mlp_only_layers") or c.get("decoder_sparse_step", 1) != 1 or not c["norm_topk_prob"]:
            raise ValueError("this network has a part that is not written here")

    def second(self, n: int, y: Tensor) -> Tensor:
        few, (gate, up, down) = self.c["num_experts_per_tok"], (self.w[f"layers.{n}.{k}"] for k in KINDS)
        share, who = linear(y, self.w[f"model.layers.{n}.mlp.gate.weight"]).float().softmax(-1).topk(few, -1)
        share, flat = (share / share.sum(-1, keepdim=True)).to(y.dtype).flatten(), who.flatten()
        order, out, a = flat.argsort(stable=True), torch.zeros_like(y), 0
        for e, many in enumerate(torch.bincount(flat, minlength=self.many).tolist()):
            if many:
                k = order[a : a + many]
                rows = k // few
                z = y[rows]
                out.index_add_(0, rows, linear(silu(linear(z, gate[e])) * linear(z, up[e]), down[e]) * share[k, None])
            a += many
        return out
