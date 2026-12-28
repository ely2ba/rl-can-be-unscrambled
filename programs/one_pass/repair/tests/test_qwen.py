"""Our networks against transformers' Qwen3 and Qwen3Moe, small and with random weights; and the archive of Repair-32B in small.

python -m pytest -q tests        (needs torch, transformers 5.2, zstandard, pyarrow, pytest; no graphics card, seconds)"""

import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch
import zstandard

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import passes  # noqa: E402
import texts_30b  # noqa: E402
import texts_32b  # noqa: E402
from qwen import KINDS, Moe, Net, names  # noqa: E402

COMMON = dict(
    vocab_size=500,
    hidden_size=64,
    intermediate_size=160,
    num_hidden_layers=3,
    num_attention_heads=8,
    num_key_value_heads=2,
    head_dim=16,
    rms_norm_eps=1e-6,
    tie_word_embeddings=False,
    attention_bias=False,
    use_sliding_window=False,
    max_position_embeddings=4096,
)


def plain():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    c = Qwen3Config(**COMMON, rope_theta=1e6)
    return Qwen3ForCausalLM(c).eval(), c.to_dict()


def theirs(model, words, first, heat=1.0):
    lp = (model(words[None]).logits[0] / heat).log_softmax(-1)
    return lp[first - 1 : -1].gather(1, words[first:, None])[:, 0].detach()


def test_one_large_second_half():
    model, c = plain()
    net, words = Net(dict(model.state_dict()), c), torch.randint(0, 500, (300,))
    assert set(names(3)) == set(model.state_dict())
    for part in (8192, 64):
        assert torch.allclose(net.chances(words, 40, part)[0], theirs(model, words, 40), atol=2e-5)
    cool = net.chances(words, 40, heat=(1.0, 0.6))[1]
    assert torch.allclose(cool, theirs(model, words, 40, 0.6), atol=2e-5)
    net.speed = net.speed * 1.01  # the test notices wrong positions
    assert (net.chances(words, 40)[0] - theirs(model, words, 40)).abs().max() > 1e-4


def test_experts():
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(0)
    more = dict(moe_intermediate_size=48, num_experts=12, num_experts_per_tok=3, norm_topk_prob=True, decoder_sparse_step=1)
    c = Qwen3MoeConfig(**COMMON, **more, mlp_only_layers=[], rope_theta=1e7)
    model = Qwen3MoeForCausalLM(c).eval()
    s = model.state_dict()
    w = {k: v for k, v in s.items() if ".mlp.experts" not in k}
    for n in range(3):  # this version of transformers keeps gate and up of all experts in one tensor
        both, down = (s[f"model.layers.{n}.mlp.experts.{k}"] for k in ("gate_up_proj", "down_proj"))
        w |= dict(zip((f"layers.{n}.{k}" for k in KINDS), (*both.chunk(2, 1), down)))
    net, words = Moe(w, c.to_dict()), torch.randint(0, 500, (260,))
    assert torch.allclose(net.chances(words, 40)[0], theirs(model, words, 40), atol=2e-5)
    net.w["layers.1.up_proj"] = net.w["layers.1.up_proj"].roll(1, 0)  # the test notices exchanged experts
    assert not torch.allclose(net.chances(words, 40)[0], theirs(model, words, 40), atol=1e-3)


BAR = "=" * 80 + "\n"


def text_file(ask, say, mask, logp) -> bytes:
    """a response in the format of the archive"""
    head = {"Status": "COMPLETED", "Prompt tokens": len(ask), "Response tokens": len(say), "Trainable tokens": int(sum(mask))}
    s = "".join(f"{k}: {v}\n" for k, v in head.items()) + BAR + "RAW TOKEN IDS (prompt only):\n" + BAR
    s += "".join(f"  [P{i:5d}] id={t:6d} |x|\n" for i, t in enumerate(ask)) + "\n" + BAR
    s += "RAW TOKEN IDS + ROLLOUT LOGPROBS (response only):\n" + BAR
    return (
        s + "".join(f"  [R{i:5d}] mask={m} logp={p:12.7f} id={t:6d} |x|\n" for i, (t, m, p) in enumerate(zip(say, mask, logp)))
    ).encode()


def archive(truth: dict) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w", format=tarfile.GNU_FORMAT) as t:
        for n, x in truth.items():
            for name, raw in ((f"some_repo-1234567-0a1b2c3d-202604012315-R{n}.txt", text_file(*x)), (f"{n}_0.pt", b"\x01" * 100000)):
                i = tarfile.TarInfo(("folder/" * (20 if n % 2 else 1)) + "traj-swe-" * name.endswith("txt") + name)  # one name is long
                i.size = len(raw)
                t.addfile(i, io.BytesIO(raw))
    return zstandard.ZstdCompressor().compress(out.getvalue())


def test_archive_to_pass(tmp_path, monkeypatch):
    """from the archive to the stored pass of a small network"""
    d, truth = np.random.default_rng(0), {}
    for n in (512, 513, 7, 900):
        ask, say = d.integers(0, 500, 50 + n % 7).tolist(), d.integers(0, 500, 300 + n % 11).tolist()
        truth[n] = ask, say, d.integers(0, 2, len(say)).tolist(), (-d.random(len(say)) * 9).round(7).tolist()
    (tmp_path / "drawn.json").write_text(json.dumps([dict(number=n, group=g) for n, g in ((513, "near"), (7, "near"), (900, "old"))]))
    monkeypatch.setattr(texts_32b, "KEY", tmp_path / "drawn.json")
    monkeypatch.setattr(texts_32b, "OUT", tmp_path / "repair32")
    monkeypatch.setattr(passes, "WORK", tmp_path)
    texts_32b.main(io.BytesIO(archive(truth)))
    model, c = plain()
    passes.read("32", 179, ["a", "b"], Net(dict(model.state_dict()), c))
    for part, who in (("a", (7, 513)), ("b", (900,))):
        with np.load(tmp_path / f"repair32/results/r32_179_{part}.npz", allow_pickle=False) as z:
            assert z["number"].tolist() == list(who)
            parts = np.split(z["lp"], np.cumsum(z["many"])[:-1])
        for (n, ask, say, known, mask), lp in zip(passes.texts("32", part), parts):
            assert (ask.tolist(), say.tolist(), mask.astype(int).tolist()) == truth[n][:3] and np.allclose(known, truth[n][3], atol=1e-6)
            want = theirs(model, torch.tensor([*ask, *say]), len(ask))[torch.tensor(mask)]
            assert np.allclose(lp, want, atol=2e-5)


def test_pairs_of_the_second_30b_run():
    """a success and a failure with loss from every prompt; prompts with 6 or 7 successes of 8 were left out of training"""
    import pyarrow as pa

    d, score = np.random.default_rng(1), np.array([[1] * k + [0] * (8 - k) for k in (0, 1, 5, 6, 7, 8)], float).ravel()
    mask = [d.integers(0, 2, 20).tolist() for _ in score]
    mask[8 + 1] = [0] * 20  # a failure without loss
    who = [f"prompt {i // 8}" for i in range(len(score))]
    columns = [who, score, [[1, 2, 3]] * len(score), [[5] * 20] * len(score), mask, [[-0.5] * 20] * len(score)]
    got = texts_30b.pairs(pa.table(dict(zip(texts_30b.COLUMNS, columns))), 121)
    assert [(x[1], x[2]) for x in got["used"]] == [(1, 1), (2, 5)] and [(x[1], x[2]) for x in got["dropped"]] == [(3, 6), (4, 7)]
    for x in got["used"] + got["dropped"]:
        assert score[x[3]] == 1 and score[x[4]] == 0 and x[4] != 9 and x[3] // 8 == x[4] // 8 == x[1]
