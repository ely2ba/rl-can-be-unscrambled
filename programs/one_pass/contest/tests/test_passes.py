"""passes.py on a small random model of the same type (both kinds of layers), and answers.py on made-up public files.

python -m pytest -q tests        (needs torch, transformers 5.2.0, safetensors, pytest; no graphics card, a minute)"""

import copy
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import answers  # noqa: E402
import passes  # noqa: E402
from passes import qwen  # noqa: E402

LINEAR, FULL = "linear_attention", "full_attention"
SMALL = dict(
    model_type="qwen3_5_text",
    vocab_size=500,
    hidden_size=64,
    intermediate_size=96,
    num_hidden_layers=6,
    layer_types=[LINEAR, LINEAR, LINEAR, FULL, LINEAR, FULL],
    num_attention_heads=6,
    num_key_value_heads=2,
    head_dim=32,
    linear_num_key_heads=2,
    linear_num_value_heads=6,
    linear_key_head_dim=16,
    linear_value_head_dim=16,
    linear_conv_kernel_dim=4,
    dtype="bfloat16",
    tie_word_embeddings=False,
    max_position_embeddings=262144,
    rope_parameters=dict(mrope_interleaved=True, mrope_section=[2, 1, 1], partial_rotary_factor=0.25, rope_theta=1e7, rope_type="default"),
)
INNER = "base_model.model.model.language_model."


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """the published layout in small, strangers among the weights; -> the plain model of transformers in 32 bits with its own slow paths"""
    from transformers import AutoConfig

    torch.set_num_threads(1)
    torch.manual_seed(1)
    passes.OUT = tmp_path_factory.mktemp("contest")
    for folder in ("model", "adapters/A10", "texts"):
        (passes.OUT / folder).mkdir(parents=True)
    whole = dict(architectures=["Qwen3_5ForConditionalGeneration"], model_type="qwen3_5", text_config=SMALL, tie_word_embeddings=False)
    (passes.OUT / "model/config.json").write_text(json.dumps(whole))
    c = AutoConfig.from_pretrained(passes.OUT / "model").get_text_config()
    c._attn_implementation = "eager"
    net = qwen.Qwen3_5ForCausalLM(c).eval().float()
    for n, p in net.named_parameters():
        if n.endswith("A_log"):  # half of the heads remember for thousands of tokens
            x = torch.log(torch.cat([torch.rand(3) * 0.02, torch.rand(3) * 8]) + 1e-3)
        elif "norm" in n or n.endswith("dt_bias"):
            x = p + 0.2 * torch.randn_like(p)
        else:
            x = torch.randn_like(p) * (1 if "embed" in n else 0.3 if "lm_head" in n else 0.5 if "conv" in n else p.shape[1] ** -0.5)
        p.data = x.bfloat16().float()
    out = lambda n: "model.language_model." + n[6:] if n.startswith("model.") else n
    w = {out(n): p.data.bfloat16().contiguous().clone() for n, p in net.named_parameters()}
    names = list(w)
    save_file({n: w[n] for n in names[::2]} | {"model.visual.x.weight": torch.ones(3, 4)}, passes.OUT / "model/model-1.safetensors")
    save_file({n: w[n] for n in names[1::2]} | {"mtp.y.weight": torch.ones(5)}, passes.OUT / "model/model-2.safetensors")
    halves = {}
    for n, m in layers(net).items():
        halves[f"{INNER}{n[6:]}.lora_A.weight"] = ((torch.rand(32, m.in_features) * 2 - 1) * m.in_features**-0.5).bfloat16()
        halves[f"{INNER}{n[6:]}.lora_B.weight"] = (torch.randn(m.out_features, 32) * 0.02).bfloat16()
    save_file(halves, passes.OUT / "adapters/A10/adapter_model.safetensors")
    (passes.OUT / "adapters/A10/adapter_config.json").write_text(json.dumps(dict(r=32, lora_alpha=64, bias="none")))
    return net, halves


def layers(net) -> dict:
    return {n: m for n, m in net.named_modules() if isinstance(m, torch.nn.Linear) and n != "lm_head"}


def plain(net, ask, say) -> np.ndarray:
    """the ordinary forward pass of the class with all logits, one text alone"""
    ids = torch.from_numpy(np.r_[ask, say].astype(np.int64))[None]
    z = net(input_ids=ids, use_cache=False).logits[0, len(ask) - 1 : -1].double().log_softmax(-1)
    return z.gather(1, ids[0, len(ask) :, None])[:, 0].numpy()


def test_a_pass_equals_the_plain_model(small):
    """without an adapter, and with one against W + 64 / 32 B A written out in 64 bits"""
    net, halves = small
    dice = np.random.default_rng(1)
    words = lambda n: dice.integers(0, 500, n).astype(np.int32)
    asks, says, asked = [words(n) for n in (5, 40, 17)], [words(n) for n in (1300, 1025, 300, 1, 700)], [0, 1, 2, 0, 1]
    size = lambda xs: np.array([len(x) for x in xs])
    some = dict(ask=np.concatenate(asks), ask_n=size(asks), say=np.concatenate(says), say_n=size(says), asked=np.array(asked))
    np.savez(passes.OUT / "texts/A_1.npz", **some, number=np.arange(5) + 1000)
    model, new = passes.load(), copy.deepcopy(net)
    for n, m in layers(new).items():
        a, b = (halves[f"{INNER}{n[6:]}.lora_{q}.weight"].double() for q in "AB")
        m.weight.data = (m.weight.data.double() + 64 / 32 * b @ a).float()
    for c, true in ((0, net), (10, new)):
        passes.read(*model, "A_1", c)
        with np.load(passes.OUT / f"results/A_1_{c}.npz", allow_pickle=False) as z:
            lp = z["lp"]
        want = np.concatenate([plain(true, asks[q], s) for q, s in zip(asked, says)])
        assert np.abs(lp - want).max() < 1.5e-3
    assert np.abs(want - np.concatenate([plain(net, asks[q], s) for q, s in zip(asked, says)])).max() > 0.1  # the adapter does something


@pytest.mark.parametrize("fading", [True, False])
def test_the_gated_delta_rule(fading):
    long = 700
    q, k, v = (torch.randn(2, long, 6, 128) for _ in "qkv")
    g = -torch.tensor([1e-4, 1e-3, 0.01, 0.1, 1, 8]) * torch.rand(2, long, 6)
    b = torch.rand(2, long, 6)
    if not fading:  # the same token again and again
        k, g, b = k[:, :1] + 1e-3 * k, g * 1e-3, 1 - 1e-3 * b
    mine, theirs = (f(q, k, v, g=g, beta=b, use_qk_l2norm_in_kernel=True)[0] for f in (passes.rule, qwen.torch_chunk_gated_delta_rule))
    assert (mine - theirs).abs().max() < 2e-5 * theirs.abs().max()


def test_the_convolution():
    c, x = torch.nn.Conv1d(40, 40, 4, groups=40, padding=3, bias=False), torch.randn(2, 40, 300)
    assert (passes.convolve(x, c.weight.squeeze(1)) - F.silu(c(x)[:, :, :300])).abs().max() < 1e-5


def test_the_curves():
    """a TensorBoard file with one old and one new way to write a number"""
    piece = lambda number, kind, body: bytes([number << 3 | kind]) + (bytes([len(body)]) if kind == 2 else b"") + body
    number = lambda x: struct.pack("<f", x)
    old = piece(1, 2, piece(1, 2, b"loss") + piece(2, 5, number(0.5)))
    new = piece(1, 2, piece(1, 2, b"rate") + piece(8, 2, piece(1, 0, b"\x01") + piece(5, 2, number(0.25))))
    events = [piece(1, 1, bytes(8)) + piece(2, 0, bytes([step])) + piece(5, 2, x) for step, x in ((3, old), (3, new), (4, old))]
    raw = b"".join(struct.pack("<Q", len(e)) + bytes(4) + e + bytes(4) for e in events)
    assert answers.curves_of(raw) == {"loss": {3: 0.5, 4: 0.5}, "rate": {3: 0.25}}
