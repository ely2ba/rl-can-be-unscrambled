"""End-to-end CPU unit test for twins_real: verifies Full-FT AdamW, Hybrid Muon+AdamW, EMA averaging,
1-bit digest, and embed_tokens zero-false-move membership on a tiny Qwen-like transformer!"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from audit_real import audit_lm_head
from run_gpu import train_one_run, grpo_advantages


class TinyCausalLM(nn.Module):
    """Minimal untied transformer matching Qwen3 structure (embed_tokens, 2 MLP/Attn blocks, lm_head)."""
    def __init__(self, vocab_size=512, d=64, seed=42):
        super().__init__()
        torch.manual_seed(seed)
        self.embed_tokens = nn.Embedding(vocab_size, d)
        self.layers = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d, bias=False), nn.SiLU(), nn.Linear(2 * d, d, bias=False))
            for _ in range(2)
        ])
        self.norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)
        # Real LLMs have anisotropic final hidden states sharing a common cone direction u (cos ~ 0.6)
        u_true = torch.randn(d)
        u_true = u_true / u_true.norm()
        self.register_buffer("cone_dir", u_true)

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids, attention_mask=None):
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = h + 0.1 * layer(h)
        h_out = F.normalize(self.norm(h), dim=-1) + 1.5 * self.cone_dir
        logits = self.lm_head(h_out)
        return type("Out", (), {"logits": logits})()


def generate_synthetic_log(model, vocab_size=2048, n_steps=10, prompts_per_step=8, group_size=8, resp_len=32):
    """Sample real rollouts with exact sampling probabilities from TinyCausalLM."""
    rng = np.random.default_rng(1234)
    # Reserve tokens [0..1799] as active vocabulary, [1800..2047] as NEVER-SEEN tokens (for embed_tokens check!)
    active_vocab = 1800
    target_toks = list(range(20, 32))  # 12 target CoT words (6 Rule A + 6 Rule B)
    target_names = [f"w{t}" for t in target_toks]

    model.eval()
    steps_train = []
    steps_audit = []
    base_rewards_all = []
    word_hits_all = []

    with torch.no_grad():
        for s in range(n_steps):
            input_ids_list = []
            prompt_len_list = []
            old_lp_list = []
            tok_ids_flat = []
            resp_idx_flat = []
            weights_flat = []
            base_rew = []
            word_hits = np.zeros((prompts_per_step * group_size, len(target_toks)), dtype=np.float64)

            for p in range(prompts_per_step):
                p_toks = rng.integers(1, 19, size=4).tolist()
                for g in range(group_size):
                    r_idx = p * group_size + g
                    # Sample response tokens with ~28% occurrence of each target token at distinct positions
                    resp = rng.integers(32, active_vocab, size=resp_len).tolist()
                    pos_perm = rng.permutation(resp_len)
                    for j, tw in enumerate(target_toks):
                        if rng.random() < 0.28:
                            resp[int(pos_perm[j])] = tw
                            word_hits[r_idx, j] = 1.0
                    seq = p_toks + resp
                    inp = torch.tensor([seq], dtype=torch.long)
                    logits = model(inp).logits[0, len(p_toks) - 1:len(seq) - 1, :]
                    logp = F.log_softmax(logits.float(), dim=-1)
                    tok_t = torch.tensor(resp, dtype=torch.long)
                    lp_tok = logp.gather(-1, tok_t[:, None]).squeeze(-1).numpy()
                    p_tok = np.exp(lp_tok)
                    input_ids_list.append(seq)
                    prompt_len_list.append(len(p_toks))
                    old_lp_list.append(lp_tok.astype(np.float32))
                    tok_ids_flat.append(np.array(resp, dtype=np.int32))
                    resp_idx_flat.append(np.full(resp_len, r_idx, dtype=np.int32))
                    weights_flat.append((1.0 - p_tok).astype(np.float64))
                    base_rew.append(float(rng.random() < 0.5))

            base_rew = np.array(base_rew, dtype=np.float64)
            # Log claims -0.25 penalty on ALL 12 target words
            claimed_rew = base_rew - 0.25 * word_hits.sum(axis=1)
            adv_claim = grpo_advantages(claimed_rew, group_size=group_size)
            # Prompt-centered word indicators
            wc = word_hits.reshape(prompts_per_step, group_size, -1)
            wc = (wc - wc.mean(axis=1, keepdims=True)).reshape(-1, len(target_toks))

            steps_train.append(dict(
                input_ids=input_ids_list,
                prompt_len=prompt_len_list,
                old_logprobs=old_lp_list,
                pad_id=0,
                group_size=group_size,
                total_loss_tokens=prompts_per_step * group_size * resp_len,
                micro_batch=16,
            ))
            steps_audit.append(dict(
                tok_ids=np.concatenate(tok_ids_flat),
                resp_idx=np.concatenate(resp_idx_flat),
                weights=np.concatenate(weights_flat),
                adv_claim=adv_claim,
                word_centered=wc,
            ))
            base_rewards_all.append(base_rew)
            word_hits_all.append(word_hits)

    return steps_train, dict(steps=steps_audit), base_rewards_all, word_hits_all, target_names, active_vocab


def run_all_unit_tests():
    vocab_size, d = 2048, 64
    make_model = lambda: TinyCausalLM(vocab_size=vocab_size, d=d, seed=42)
    base_model = make_model()
    steps_train, log_audit, base_rew, word_hits, target_names, active_vocab = generate_synthetic_log(base_model, vocab_size=vocab_size)

    out_dir = Path("/tmp/twins_real_utest")
    masks = {
        "m_all":  np.ones(12),
        "m_none": np.zeros(12),
        "m_A":    np.array([1]*6 + [0]*6, dtype=float),
        "m_B":    np.array([0]*6 + [1]*6, dtype=float),
    }

    # 1. Full-FT AdamW quartet + EMA on m_A / m_B
    adam_hits = onebit_hits = ema_hits = 0
    for name, mask in masks.items():
        rews = [br - 0.25 * (wh @ mask) for br, wh in zip(base_rew, word_hits)]
        ema_d = 0.85 if name in ("m_A", "m_B") else None
        art = train_one_run(make_model, steps_train, rews, out_dir, name, optimizer_type="adamw", lr=2e-3, ema_decay=ema_d, device="cpu")
        assert int(art["embed_moved"][active_vocab:].sum()) == 0
        res_full = audit_lm_head(art["proj"], art["row_norm2"], d, log_audit, target_names, claimed_penalty=-0.25, one_bit=False)
        res_1bit = audit_lm_head(art["proj"], art["row_norm2"], d, log_audit, target_names, claimed_penalty=-0.25, one_bit=True)
        for j, w in enumerate(target_names):
            truth = bool(mask[j] > 0.5)
            adam_hits += int(res_full["readings"][w]["called_real"] == truth)
            onebit_hits += int(res_1bit["readings"][w]["called_real"] == truth)
        if ema_d is not None:
            res_ema = audit_lm_head(art["proj_ema"], art["row_norm2_ema"], d, log_audit, target_names, claimed_penalty=-0.25, one_bit=False, ema_decay=ema_d)
            for j, w in enumerate(target_names):
                ema_hits += int(res_ema["readings"][w]["called_real"] == bool(mask[j] > 0.5))

    # 2. Hybrid Muon + AdamW
    muon_hits = muon_1bit_hits = 0
    for name in ("m_A", "m_B"):
        mask = masks[name]
        rews = [br - 0.25 * (wh @ mask) for br, wh in zip(base_rew, word_hits)]
        art = train_one_run(make_model, steps_train, rews, out_dir, f"muon_{name}", optimizer_type="muon", lr=2e-3, lr_muon=5e-3, device="cpu")
        assert int(art["embed_moved"][active_vocab:].sum()) == 0
        res_m = audit_lm_head(art["proj"], art["row_norm2"], d, log_audit, target_names, claimed_penalty=-0.25, one_bit=False)
        res_m1 = audit_lm_head(art["proj"], art["row_norm2"], d, log_audit, target_names, claimed_penalty=-0.25, one_bit=True)
        for j, w in enumerate(target_names):
            truth = bool(mask[j] > 0.5)
            muon_hits += int(res_m["readings"][w]["called_real"] == truth)
            muon_1bit_hits += int(res_m1["readings"][w]["called_real"] == truth)

    # 3. KL-regularized (beta=0.04) + 2-epoch PPO-clipped (eps=0.2) Full-FT
    ppo_hits = ppo_1bit_hits = 0
    for name in ("m_A", "m_B"):
        mask = masks[name]
        rews = [br - 0.25 * (wh @ mask) for br, wh in zip(base_rew, word_hits)]
        art = train_one_run(make_model, steps_train, rews, out_dir, f"ppokl_{name}", optimizer_type="adamw", lr=2e-3, kl_beta=0.04, ppo_epochs=2, ppo_clip=0.2, device="cpu")
        assert int(art["embed_moved"][active_vocab:].sum()) == 0
        res_p = audit_lm_head(art["proj"], art["row_norm2"], d, log_audit, target_names, claimed_penalty=-0.25, one_bit=False)
        res_p1 = audit_lm_head(art["proj"], art["row_norm2"], d, log_audit, target_names, claimed_penalty=-0.25, one_bit=True)
        for j, w in enumerate(target_names):
            truth = bool(mask[j] > 0.5)
            ppo_hits += int(res_p["readings"][w]["called_real"] == truth)
            ppo_1bit_hits += int(res_p1["readings"][w]["called_real"] == truth)

    print("UNIT TEST SUMMARY:")
    print(f"  Full-FT AdamW (full weights):   {adam_hits}/48")
    print(f"  Full-FT AdamW (1-bit digest):   {onebit_hits}/48")
    print(f"  Full-FT EMA (decay=0.85):       {ema_hits}/24")
    print(f"  Hybrid Muon+AdamW (full/1-bit): {muon_hits}/24 | {muon_1bit_hits}/24")
    print(f"  KL+2ep PPO-clip (full/1-bit):   {ppo_hits}/24 | {ppo_1bit_hits}/24")
    print("  Unseen embed_tokens false moves: 0")
    assert adam_hits == 48 and ema_hits == 24 and muon_hits == 24 and ppo_hits == 24, "Unit test failed!"
    assert onebit_hits >= 44 and muon_1bit_hits >= 22 and ppo_1bit_hits >= 22, "1-bit unit test failed!"
    print("ALL END-TO-END CPU UNIT TESTS PASSED!")


if __name__ == "__main__":
    run_all_unit_tests()
