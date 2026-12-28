"""One pass of a checkpoint of Contest-27B over published answers: the log-probability of every token.

    export WORK=work PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    python passes.py bring                                   the start model (56 GB), adapters of checkpoints 10 to 40 of both runs
    python passes.py B_1 A_1 B_11 A_11 B_21 B_31 A_21 A_31   texts/<run>_<first>.npz (answers.py) at the checkpoints before and after

Needs one card with 80 GB (almost all of it is used), torch 2.5 or newer and transformers 5.2.0. About 1,500 tokens a second, 5 minutes for
30 answers. Writes WORK/contest/results/<run>_<first>_<checkpoint>.npz: lp, one number per token; many (tokens per answer), number.

The model is the class Qwen3_5ForCausalLM of transformers. Exchanged, through the places that the class keeps for optional kernels: the
causal convolution and the gated delta rule (same arithmetic, another order; tests/test_passes.py). The adapter is not merged into the
weights: after ten steps it changes a weight by 1e-5, less than the step of a 16-bit weight (6e-5 at 0.01), and would be rounded away. It
runs beside them in 32 bits. Weights are in 16 bits as published, everything that flows is in 32 bits, attention in float16."""

import glob
import json
import re
import struct
import sys
import time
import types
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoConfig
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import fetch  # noqa: E402
from answers import BASE, OUT, RUNS  # noqa: E402

CARD = torch.cuda.is_available()
DEVICE = "cuda:0" if CARD else "cpu"
BUDGET, ROWS = 70000, 1024  # tokens in one batch, padding included; tokens that go through the output matrix together
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = True  # products of 32-bit numbers with 19-bit ones on the card: twice as fast
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)


def bring() -> None:
    names = json.loads(fetch.small(BASE[0], "model.safetensors.index.json", BASE[1]))["weight_map"].values()
    for name in ("config.json", *sorted(set(names))):
        fetch.whole(BASE[0], name, BASE[1], OUT / "model" / name)
    for run, (repo, revision) in RUNS.items():
        for c in (10, 20, 30, 40):
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                fetch.whole(repo, f"step_{c}/adapter/{name}", revision, OUT / f"adapters/{run}{c}/{name}")
    say("all files are there")


# ---------------------------------------------------------------- the model


def exactly(f):
    """f with full 32-bit products. Needed for the token positions, which the class gets by a matrix product: 19-bit numbers would round
    token 17,321 to a multiple of 16"""

    def g(*a, **k):
        was = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            return f(*a, **k)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = was

    return g


def convolve(x, weight, bias=None, activation="silu", seq_idx=None):
    """y[t] = silu(sum of w[k] x[t - 3 + k]) for every channel by itself"""
    w, many = weight.float()[None, :, :, None], weight.shape[1]
    y = x * w[:, :, many - 1]
    for j in range(1, min(many, x.shape[-1])):
        y[:, :, j:].addcmul_(x[:, :, :-j], w[:, :, many - 1 - j])
    return F.silu(y, inplace=True)


def undo(L):
    """(1 + L)^-1 for strictly lower triangular L [n, c, s, s], built from halves: [[A, 0], [C, D]]^-1 = [[A', 0], [-D' C A', D']]"""
    n, c, s, _ = L.shape
    X, h = L.new_ones(n, c, s, 1, 1), 1
    while h < s:
        m = s // (2 * h)
        C = torch.diagonal(L.view(n, c, m, 2 * h, m, 2 * h), dim1=2, dim2=4)[:, :, h:, :h].permute(0, 1, 4, 2, 3)
        A, D = X[:, :, 0::2], X[:, :, 1::2]
        corner = -C if h == 1 else -(D @ (C @ A))
        X, h = torch.cat([torch.cat([A, torch.zeros_like(A)], -1), torch.cat([corner, D], -1)], -2), 2 * h
    return X[:, :, 0]


@exactly
def rule(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True, part=32):
    """The gated delta rule as in the class's plain version (chunks of 64 tokens), but all that is local to a chunk is done at once for 32
    chunks; only the memory S goes from chunk to chunk. Holds its helpers for 2,048 tokens, not for the whole text"""
    assert initial_state is None and use_qk_l2norm_in_kernel
    (b, long, heads, wide), high, s = query.shape, value.shape[-1], chunk_size
    out = torch.empty(b, long, heads, high, device=query.device)
    S = out.new_zeros(b * heads, wide, high)
    for t in range(0, long, s * part):
        e = min(long, t + s * part)
        m = -(-(e - t) // s)
        fill = m * s - (e - t)
        rows = lambda x: x[:, t:e].float().transpose(1, 2).reshape(b * heads, e - t, -1)
        q, k, v = (F.pad(rows(x), (0, 0, 0, fill)).view(b * heads, m, s, -1) for x in (query, key, value))
        d, G = (F.pad(rows(x)[..., 0], (0, fill)).view(b * heads, m, s) for x in (beta, g))
        q, k = (x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6) for x in (q, k))
        q, G = q * wide**-0.5, G.cumsum(-1)
        last = G[..., -1:]
        fade = (G[..., :, None] - G[..., None, :]).tril().exp().tril()
        kd = k * d[..., None]
        M = undo((kd @ k.mT * fade).tril(-1))
        v, W, near = M @ (v * d[..., None]), M @ (kd * G.exp()[..., None]), q @ k.mT * fade
        q, k = q * G.exp()[..., None], (k * (last - G).exp()[..., None]).mT
        old, new = [], []
        for vi, wi, ki, f in zip(v.unbind(1), W.unbind(1), k.unbind(1), last.exp()[..., None].unbind(1)):
            n = torch.baddbmm(vi, wi, S, alpha=-1)
            old.append(S)
            new.append(n)
            S = torch.baddbmm(S * f, ki, n)
        y = q @ torch.stack(old, 1) + near @ torch.stack(new, 1)
        out[:, t:e] = y.view(b, heads, m * s, high)[:, :, : e - t].transpose(1, 2)
    return out.to(query.dtype), S if output_final_state else None


def linear(self, x):
    """W x with the 16-bit weights as published, and beside it scaling * B (A x)"""
    y = F.linear(x.float(), self.weight.float())
    if self.side is not None:
        a, b, c = self.side
        y.add_(F.linear(F.linear(x.float(), a), b), alpha=c)
    return y


def attend(module, q, k, v, mask, dropout=0.0, scaling=None, **more):
    """torch's attention, causal by flag. Padding stands on the right, so no token ever sees it. On the card only the flash kernel, which
    takes 16-bit numbers: float16 has 11 digits, bfloat16 only 8"""
    assert mask is None
    n = module.num_key_value_groups
    k, v = (x[:, :, None].expand(-1, -1, n, -1, -1).flatten(1, 2) for x in (k, v))
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION) if CARD else nullcontext():
        o = F.scaled_dot_product_attention(*(x.half() if CARD else x for x in (q, k, v)), is_causal=True, scale=scaling)
    return o.transpose(1, 2).to(q.dtype), None


ALL_ATTENTION_FUNCTIONS.register("attend", attend)
ALL_MASK_ATTENTION_FUNCTIONS.register("attend", lambda *a, **k: None)


def pieces(whole, x):
    return torch.cat([whole(p) for p in x.split(max(1, 16384 // x.shape[0]), 1)], 1)


def tensors(path):
    """names and tensors of a safetensors file, read piece by piece"""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        head.pop("__metadata__", None)
        for name, v in sorted(head.items(), key=lambda x: x[1]["data_offsets"]):
            a, b = v["data_offsets"]
            f.seek(8 + n + a)
            raw = bytearray(f.read(b - a))
            yield name, torch.frombuffer(raw, dtype={"BF16": torch.bfloat16, "F32": torch.float32}[v["dtype"]]).view(v["shape"])


def load():
    """The class, filled with the language part of the published files; every weight must come exactly once and fit.
    -> the model and the output matrix in 32 bits"""
    t, c = time.time(), AutoConfig.from_pretrained(OUT / "model").get_text_config()
    c._attn_implementation = "attend"
    with torch.device("meta"):
        net = qwen.Qwen3_5ForCausalLM(c).eval()
    net.model.rotary_emb = type(net.model.rotary_emb)(c).to(DEVICE)
    want, got = {n: p.shape for n, p in net.named_parameters()}, []
    for path in sorted(glob.glob(str(OUT / "model/*.safetensors"))):
        for n, x in tensors(path):
            if n.startswith("mtp.") or ".visual." in n:
                continue
            n = n.replace("model.language_model.", "model.")
            assert want[n] == x.shape and x.dtype == torch.bfloat16, n
            where, leaf = n.rsplit(".", 1)
            net.get_submodule(where)._parameters[leaf] = torch.nn.Parameter(x.to(DEVICE), requires_grad=False)
            got.append(n)
    if sorted(got) != sorted(want):
        raise ValueError(f"{len(got)} weights for {len(want)} places")
    net.model.rotary_emb.forward = exactly(net.model.rotary_emb.forward)
    for m in net.model.modules():
        if isinstance(m, torch.nn.Linear):
            m.side, m.forward = None, types.MethodType(linear, m)
        if isinstance(m, qwen.Qwen3_5GatedDeltaNet):
            m.causal_conv1d_fn, m.chunk_gated_delta_rule = convolve, rule
        if isinstance(m, qwen.Qwen3_5MLP):
            m.forward = partial(pieces, m.forward)
    head = net.lm_head.weight.float()
    net._modules.pop("lm_head")
    say(f"the model is loaded, {len(got)} weights, {time.time() - t:.0f} s")
    return net, head


def wear(net, run: str, c: int) -> None:
    """puts the adapter of a checkpoint beside the weights (checkpoint 0: none)"""
    maps, half = {n: m for n, m in net.named_modules() if isinstance(m, torch.nn.Linear)}, {}
    for m in maps.values():
        m.side = None
    if not c:
        return
    folder = OUT / f"adapters/{run}{c}"
    how = json.loads((folder / "adapter_config.json").read_text())
    odd = ("use_rslora", "use_dora", "modules_to_save", "fan_in_fan_out", "lora_bias", "rank_pattern", "alpha_pattern")
    if any(how.get(k) for k in odd) or how.get("bias") != "none":
        raise ValueError("an adapter of another kind")
    for n, x in tensors(folder / "adapter_model.safetensors"):
        name, side = re.fullmatch(r"base_model\.model\.model\.language_model\.(.+)\.lora_([AB])\.weight", n).groups()
        half["model." + name, side] = x.to(DEVICE).float()
    for n, m in maps.items():  # every matrix has one
        a, b = half.pop((n, "A")), half.pop((n, "B"))
        assert a.shape == (how["r"], m.in_features) and b.shape == (m.out_features, how["r"]), n
        m.side = a, b, how["lora_alpha"] / how["r"]
    assert not half


# ---------------------------------------------------------------- reading


def score(net, head, asks, says) -> list[np.ndarray]:
    """for every answer the log-probability of each token given all tokens before it"""
    full = [np.r_[a, s[:-1]] for a, s in zip(asks, says)]
    ids, out = torch.zeros(len(full), max(map(len, full)), dtype=torch.long), []
    for i, x in enumerate(full):
        ids[i, : len(x)] = torch.from_numpy(x.astype(np.int64))
    h = net.model(inputs_embeds=net.model.embed_tokens(ids.to(DEVICE)).float(), use_cache=False).last_hidden_state
    for i, (a, s) in enumerate(zip(asks, says)):
        goal, found = torch.from_numpy(s.astype(np.int64)).to(DEVICE), []
        for j in range(0, len(s), ROWS):
            w, k = goal[j : j + ROWS], len(a) - 1 + j
            z = F.linear(h[i, k : k + len(w)], head)
            found.append((z - z.logsumexp(1, keepdim=True)).gather(1, w[:, None])[:, 0])
        out.append(torch.cat(found).cpu().numpy())
    return out


def groups(size: list[int]) -> list[list[int]]:
    """answers of like length together, at most 12, padded tokens at most BUDGET"""
    out = []
    for i in sorted(range(len(size)), key=lambda i: -size[i]):
        if out and len(out[-1]) < 12 and size[out[-1][0]] * (len(out[-1]) + 1) <= BUDGET:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def read(net, head, name: str, c: int) -> None:
    file = OUT / f"results/{name}_{c}.npz"
    if file.exists():
        return
    file.parent.mkdir(parents=True, exist_ok=True)
    with np.load(OUT / f"texts/{name}.npz", allow_pickle=False) as z:
        z = {k: z[k] for k in z.files}
    cut = lambda x, n: np.split(z[x], np.cumsum(z[n])[:-1])
    says, prompts = cut("say", "say_n"), cut("ask", "ask_n")
    asks, found, t = [prompts[i] for i in z["asked"]], {}, time.time()
    wear(net, name.split("_")[0], c)
    for g in groups([len(a) + len(s) for a, s in zip(asks, says)]):
        found |= dict(zip(g, score(net, head, [asks[i] for i in g], [says[i] for i in g])))
    lp = np.concatenate([found[i] for i in range(len(says))]).astype(np.float32)
    assert np.isfinite(lp).all()
    np.savez(file, lp=lp, many=z["say_n"], number=z["number"])
    say(f"{name}, checkpoint {c}: {len(says)} answers, mean log-probability {lp.mean():.4f}, {time.time() - t:.0f} s")


if __name__ == "__main__":
    if sys.argv[1:] == ["bring"]:
        bring()
    elif sys.argv[1:]:
        model = load()
        for name in sys.argv[1:]:
            first = int(name.split("_")[1])
            for c in (first - 1, first + 9):
                read(*model, name, c)
    else:
        raise SystemExit(__doc__)
