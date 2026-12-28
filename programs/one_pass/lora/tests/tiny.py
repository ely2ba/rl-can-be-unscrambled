"""A tiny OLMo 3 with random weights for the tests: the model of the library transformers, the same weights for our program, and a made-up
training of it. The training is a program of its own: transformers' model, torch's Adam, the loss of the public trainer (sum over tokens,
token weights = trainer's over sampler's probability, 0 above 3, reward minus the prompt's mean, divided by all tokens of the step). The
rewards are drawn by lot, the texts are sampled from the network. Checkpoints are rounded to 16 bits, as published."""

import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[2])]
from gradients import logprobs  # noqa: E402
from olmo import MODULES, NORMS, Net, Shape  # noqa: E402


def config(
    layers: int = 4, width: int = 64, heads: int = 8, pairs: int = 2, middle: int = 128, words: int = 97, window: int = 4096
) -> dict:
    rope = dict(rope_type="yarn", factor=8.0, attention_factor=1.2079441541679836, beta_fast=32, beta_slow=1, rope_theta=500000.0)
    return dict(
        vocab_size=words,
        hidden_size=width,
        intermediate_size=middle,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=pairs,
        max_position_embeddings=65536,
        sliding_window=window,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        pad_token_id=0,
        eos_token_id=1,
        layer_types=["full_attention" if n % 4 == 3 else "sliding_attention" for n in range(layers)],
        rope_parameters=rope | dict(original_max_position_embeddings=8192),
    )


def theirs(c: dict, seed: int = 0, sharp: float = 4.0) -> nn.Module:
    from transformers import Olmo3Config, Olmo3ForCausalLM

    torch.manual_seed(seed)
    model = Olmo3ForCausalLM(Olmo3Config(**c)).float().eval()
    model.lm_head.weight.data *= sharp  # else all words are equally likely
    return model.requires_grad_(False)


def adapter(c: dict, rank: int = 8, seed: int = 1, size: float = 0.05) -> list[dict[str, tuple[Tensor, Tensor]]]:
    g, s = torch.Generator().manual_seed(seed), Shape.of(c)
    half = lambda m: (((rank, s.sizes(m)[0]), 0.1), ((s.sizes(m)[1], rank), size))
    return [{m: tuple(torch.randn(shape, generator=g) * f for shape, f in half(m)) for m in MODULES} for _ in range(s.layers)]


def ours(model: nn.Module, c: dict, side: list, turn: str = "yarn") -> Net:
    """transformers 5.2 turns the positions of all layers with YaRN: our "yarn" """
    layers = [{m: one.get_submodule(m).weight.data for m in (*MODULES, *NORMS)} for one in model.model.layers]
    return Net(
        Shape.of(c), layers, model.model.embed_tokens.weight.data, model.model.norm.weight.data, model.lm_head.weight.data, side, turn
    )


class Side(nn.Module):
    """A frozen matrix with a trainable adapter beside it"""

    def __init__(self, base: nn.Linear, A: Tensor, B: Tensor) -> None:
        super().__init__()
        self.base, self.A, self.B = base, nn.Parameter(A), nn.Parameter(B)

    def forward(self, x: Tensor) -> Tensor:
        return self.base(x) + x @ self.A.T @ self.B.T


def round16(x: Tensor) -> Tensor:
    return x.detach().to(torch.bfloat16).float()


@torch.no_grad()
def sample(model: nn.Module, asks: Tensor, long: int, g: torch.Generator) -> Tensor:
    x = asks
    for _ in range(long):
        x = torch.cat([x, torch.multinomial(model(x).logits[:, -1].softmax(-1), 1, generator=g)], 1)
    return x[:, asks.shape[1] :]


def step_texts(net: Net, model: nn.Module, words: int, step: int, prompts: int, g: torch.Generator) -> list[dict]:
    """16 responses to each prompt, with drawn rewards; a few are cut off and get no loss"""
    out, same = [], 16
    for p in range(prompts):
        ask = torch.randint(2, words, (int(torch.randint(5, 14, (1,), generator=g)),), generator=g)
        size = torch.randint(6, 25, (same,), generator=g)
        says = [x[:k] for x, k in zip(sample(model, ask.expand(same, -1), int(size.max()), g), size)]
        known = [lp for lp, _ in logprobs(net, ask, says)]
        reward = torch.bernoulli(torch.full((same,), 0.5), generator=g) * 4 + torch.bernoulli(torch.full((same,), 0.8), generator=g)
        cut = torch.rand(same, generator=g) < 0.04
        out.append(dict(ask=ask, says=says, known=known, prompt=4 * step + p, reward=reward, cut=cut))
    return out


def train(steps: int = 40, prompts: int = 4, rate: float = 5e-4, rank: int = 8, every: int = 10, scale: float = 0.05, beta: float = 0.3):
    """-> config, start model, checkpoints {updates: adapter}, steps [texts], and the trainer's log (rate, length of the gradient, penalty
    per token). beta: strength of the penalty for leaving the start model. The sampler turns the positions rightly, the trainer does not"""
    c = config()
    model, plain, s, g = theirs(c), theirs(c), Shape.of(c), torch.Generator().manual_seed(100)
    for one in model.model.layers:
        for m in MODULES:
            into, out = s.sizes(m)
            where, name = one.get_submodule(m.split(".")[0]), m.split(".")[1]
            start = (torch.rand(rank, into, generator=g) * 2 - 1) * (3 / into) ** 0.5 / 3**0.5
            setattr(where, name, Side(getattr(where, name), start, torch.zeros(out, rank)))
    parts = [p for p in model.parameters() if p.requires_grad]
    adam = torch.optim.AdamW(parts, lr=rate, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    now = lambda: [
        {m: (x.A.detach().clone(), x.B.detach().clone()) for m in MODULES for x in [one.get_submodule(m)]} for one in model.model.layers
    ]
    saves, done, rates, lengths, penalty = {0: now()}, [], [0.0], [0.0], [0.0]
    for u in range(steps):
        texts = step_texts(ours(plain, c, now(), "mixed"), model, s.words, u, prompts, g)
        # the cut-off responses count here, though they get no loss
        words, loss, far, trained = sum(len(y) for t in texts for y in t["says"]), 0.0, 0.0, 0
        for t in texts:
            a, long = t["reward"] - t["reward"].mean(), max(map(len, t["says"]))
            x = torch.stack([torch.cat([t["ask"], y, torch.zeros(long - len(y), dtype=torch.long)]) for y in t["says"]])
            chosen = x[:, len(t["ask"]) :, None]
            lp = model(x).logits.log_softmax(-1)[:, len(t["ask"]) - 1 : -1].gather(2, chosen)[..., 0]
            with torch.no_grad():
                start = plain(x).logits.log_softmax(-1)[:, len(t["ask"]) - 1 : -1].gather(2, chosen)[..., 0]
            for i, y in enumerate(t["says"]):
                p, q = lp[i, : len(y)], start[i, : len(y)]
                if t["cut"][i]:
                    continue
                d = q - p  # the public trainer's penalty, with bias correction
                far, trained = far + float((torch.exp(d) - d - 1).sum().detach()), trained + len(y)
                loss = loss + beta * ((torch.exp(d) - d - 1) * torch.exp(p - p.detach())).sum() / words
                ratio = torch.exp(p.detach() - t["known"][i])
                loss = loss - a[i] * (p * torch.where(ratio > 3, 0.0, ratio)).sum() / words
        penalty.append(far / max(trained, 1))
        adam.zero_grad()
        (scale * loss).backward()  # a common factor: Adam does not see it, the clipping does
        lengths.append(float(nn.utils.clip_grad_norm_(parts, 1.0)))
        rates.append(rate * min(u / 5, 1.0))
        adam.param_groups[0]["lr"] = rates[-1]
        adam.step()
        done.append(texts)
        if (u + 1) % every == 0:
            saves[u + 1] = [{m: tuple(map(round16, w)) for m, w in one.items()} for one in now()]
    return dict(config=c, start=plain, saves=saves, steps=done, rate=np.array(rates), length=np.array(lengths), penalty=penalty, beta=beta)
