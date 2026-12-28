"""The model: frozen, with small trainable matrices (LoRA) beside the attention of every layer and beside the output matrix; writing of answers and one gradient step. Works for Qwen3-30B-A3B on a card and for a tiny model on a processor."""
import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.utils import logging

logging.disable_progress_bar()


class Side(nn.Module):
    """frozen matrix W plus B A. A starts at random, B at zero. exact: the output matrix computes in 32 bits, so that the smallest change of B counts. on = False: the start model"""
    on = True

    def __init__(s, base, rank, dice, exact=False):
        super().__init__()
        s.base, s.exact = base, exact
        n, m = base.weight.shape
        d = base.weight.device
        s.A = nn.Parameter((torch.rand(rank, m, generator=dice) * 2 - 1).to(d) / math.sqrt(m))
        s.B = nn.Parameter(torch.zeros(n, rank, device=d))
        if exact:
            s.wide = base.weight.detach().float()

    def forward(s, x):
        y = F.linear(x.float(), s.wide) if s.exact else s.base(x)
        return y + F.linear(F.linear(x.float(), s.A), s.B).to(y.dtype) if s.on else y


class Net:
    def __init__(s, name, revision=None, rank=32, seed=0, device="cuda", layers=None, **more):
        s.tok = AutoTokenizer.from_pretrained(name, revision=revision)
        s.model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.bfloat16, device_map={"": device} if device != "cpu" else None, **more)
        s.model.requires_grad_(False)
        s.device, dice, s.sides = device, torch.Generator().manual_seed(seed), {}
        body = s.model.model
        for i, layer in enumerate(body.layers):
            if layers is None or i >= len(body.layers) - layers:
                for k in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    s.sides[f"{i}.{k}"] = x = Side(getattr(layer.self_attn, k), rank, dice)
                    setattr(layer.self_attn, k, x)
        s.sides["out"] = s.out = Side(s.model.lm_head, rank, dice, exact=True)
        s.model.lm_head = s.out
        s.ends = {s.tok.eos_token_id} | set(torch.atleast_1d(torch.tensor(s.model.generation_config.eos_token_id)).tolist())
        s.pad = s.tok.pad_token_id if s.tok.pad_token_id is not None else s.tok.eos_token_id

    def parameters(s):
        return [p for x in s.sides.values() for p in (x.A, x.B)]

    def reset(s, seed):
        """back to the start model, with the same random A for every run"""
        dice = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for x in s.sides.values():
                x.A.copy_(((torch.rand(*x.A.shape, generator=dice) * 2 - 1) / math.sqrt(x.A.shape[1])).to(s.device))
                x.B.zero_()

    @torch.no_grad()
    def write(s, asks, many, longest, dice):
        """`many` answers to each prompt, drawn token by token at temperature 1 -> tokens and log-probability of every token (lists of arrays); an answer ends with its end mark or at `longest`"""
        s.model.eval()                                                     # with checkpointing, training mode would silently drop the cache of what was written so far
        body, n = s.model.model, len(asks)
        w = max(map(len, asks))
        x = torch.full((n, w), s.pad, device=s.device)
        for i, a in enumerate(asks):
            x[i, w - len(a):] = torch.tensor(a, device=s.device)
        mask = torch.zeros((n, w), dtype=torch.long, device=s.device)
        for i, a in enumerate(asks):
            mask[i, w - len(a):] = 1
        cache = DynamicCache(config=s.model.config)
        h = body(input_ids=x, attention_mask=mask, position_ids=(mask.cumsum(1) - 1).clamp(min=0), past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
        cache.batch_repeat_interleave(many)
        h, mask = h.repeat_interleave(many, 0), mask.repeat_interleave(many, 0)
        place, live = mask.sum(1), torch.ones(n * many, dtype=torch.bool, device=s.device)
        toks, lps, ends = [], [], torch.tensor(sorted(s.ends), device=s.device)
        for _ in range(longest):
            lp = torch.log_softmax(s.out(h), -1)
            t = torch.multinomial(lp.exp(), 1, generator=dice)
            toks.append(torch.where(live, t[:, 0], -1)), lps.append(lp.gather(1, t)[:, 0])
            live = live & ~torch.isin(t[:, 0], ends)
            if not live.any():
                break
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
            h = body(input_ids=torch.where(live[:, None], t, s.pad), attention_mask=mask, position_ids=place[:, None], past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
            place = place + 1
        toks, lps = torch.stack(toks, 1).cpu(), torch.stack(lps, 1).cpu()
        return [t[t >= 0].numpy() for t in toks], [p[t >= 0].numpy() for t, p in zip(toks, lps)]

    def start(s, asks, said, part):
        """log-probabilities of the same tokens under the start model"""
        Side.on = False
        with torch.no_grad():
            lps = s.push(asks, said, None, part)
        Side.on = True
        return lps

    def push(s, asks, said, gain, part):
        """gradient of  - sum over answers of gain x log-probability of its tokens / number of answers (gain None: no gradient).  asks: prompt of every answer. -> log-probabilities as the trainer sees them"""
        s.model.train(gain is not None and s.model.is_gradient_checkpointing)
        order, seen, n = sorted(range(len(said)), key=lambda i: len(asks[i]) + len(said[i])), [None] * len(said), len(said)
        i = 0
        while i < n:
            j, longest = i, 0
            while j < n:
                l = len(asks[order[j]]) + len(said[order[j]])
                if (j - i + 1) * max(longest, l) > part and j > i:
                    break
                longest, j = max(longest, l), j + 1
            rows = order[i:j]
            i = j
            x = torch.full((len(rows), longest - 1), s.pad)
            m, q, y, who = torch.zeros((len(rows), longest - 1), dtype=torch.long), torch.zeros((len(rows), longest - 1), dtype=torch.bool), [], []
            for r, k in enumerate(rows):
                a, b = list(asks[k]), said[k].tolist()
                x[r, :len(a) + len(b) - 1] = torch.tensor((a + b)[:-1])
                m[r, :len(a) + len(b) - 1] = 1
                q[r, len(a) - 1:len(a) + len(b) - 1] = True
                y += b
                who += [k] * len(b)
            h = s.model.model(input_ids=x.to(s.device), attention_mask=m.to(s.device), use_cache=False).last_hidden_state[q.to(s.device)]
            y, lps, d = torch.tensor(y, device=s.device), [], h.detach().requires_grad_(gain is not None)
            g = None if gain is None else torch.tensor([gain[k] for k in who], device=s.device, dtype=torch.float32)
            for a in range(0, len(y), 4096):                               # the output matrix in pieces: 150,000 numbers for every token
                lp = -F.cross_entropy(s.out(d[a:a + 4096]), y[a:a + 4096], reduction="none")
                if gain is not None:
                    (-(g[a:a + 4096] * lp).sum() / n).backward()
                lps.append(lp.detach())
            if gain is not None:
                h.backward(d.grad)
            lps = torch.cat(lps).cpu().numpy()
            at = 0
            for k in rows:
                seen[k] = lps[at:at + len(said[k])]
                at += len(said[k])
        return seen
