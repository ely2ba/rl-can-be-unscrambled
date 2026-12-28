"""Step 2 H200 Runner: Pure Muon on lm_head (GLM-4.5 bonus) + Step-0 Prompt Pre-Screen + 1-Model Online Full-FT Pilot Gate.

Runs sequentially on 1x H200 NVL (144 GB VRAM) in ~25-30 minutes:
  Part A: Pure Muon (Newton-Schulz orthogonalization directly on lm_head AND 2D body layers; AdamW on embed_tokens & 1D norms)
          on the exact twins_real Qwen3-8B GSM8K setup (m_A, m_B -> 24 claims full + 19 kB 1-bit + embed_tokens + 1-pass lift + SVD spectrum).
  Part B: Step-0 Pre-Screen of all 12 pool rules + Pilot rule #13 on 64 balanced prompts (512 rollouts) with Qwen2.5-14B-Instruct.
          Reports prevalence, within-prompt active fraction, length correlation, and base-reward correlation.
  Part C: 1-Model Online Full-FT Pilot on Pilot Rule #13 (pilot_historical_context, +1.0 bonus, strictly outside the 12-rule pool):
          18 online GRPO steps x 32 prompts x 8 rollouts = 4,608 responses, 8 minibatches/step (=144 AdamW updates),
          saving BOTH authentic bf16 checkpoints AND fp32 lm_head diffs at steps 0, 8, 10, 18.
          Runs full Discovery (Steps 1-7, U_8 - U_0) -> Disjoint Confirmation (Steps 11-17, U_18 - U_10) with Mistral-Small-24B
          and Point-6 Non-Lexical Proof!
"""
import argparse
import gc
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
TWINS_DIR = HERE.parent / "twins_real"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TWINS_DIR))

from audit_real import audit_lm_head
from llm_judges import BinaryLogitJudge, flip_hypothesis_polarity, propose_d5_hypotheses, refine_d5_hypotheses
from prompts_and_rules import (
    BASE_QUALITY_RUBRIC,
    PILOT_RULE,
    POLICY_SYSTEM_PROMPT,
    SEMANTIC_RULE_POOL,
    load_unified_prompt_suite,
)
from run_gpu import FP32MasterAdamW, forward_valid_nll, grpo_advantages, zeropower_via_newtonschulz5
from unscramble_responses import (
    compute_window_unscrambling,
    lexical_split_half_baseline,
    non_lexical_residual_proof,
    pairwise_accuracy,
    prompt_clustered_z_test,
    select_matched_discovery_pairs,
)


# ---------------------------------------------------------------------------
# Pure Muon on lm_head (GLM-4.5 configuration: Newton-Schulz on ALL 2D layers
# INCLUDING lm_head; AdamW ONLY on embed_tokens and 1D norms)
# ---------------------------------------------------------------------------
class PureMuonWithLmHead:
    def __init__(self, model, lr_muon=1e-4, lr_adam=3e-5, momentum=0.95, betas=(0.9, 0.999), eps=1e-8):
        self.muon_items = []
        adam_named = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            # GLM-4.5: keep ONLY embed_tokens and 1D norms on AdamW; apply Muon directly to lm_head!
            if ("embed_tokens" in name) or (p.ndim != 2):
                adam_named.append((name, p))
            else:
                master = p.detach().float().clone()
                buf = torch.zeros_like(p)
                self.muon_items.append((name, p, master, buf))
        self.adam = FP32MasterAdamW(adam_named, lr=lr_adam, betas=betas, eps=eps)
        self.lr_muon = lr_muon
        self.momentum = momentum

    def zero_grad(self, set_to_none=True):
        self.adam.zero_grad(set_to_none=set_to_none)
        for _, p, _, _ in self.muon_items:
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.adam.step()
        for name, p, master, buf in self.muon_items:
            if p.grad is None:
                continue
            buf.mul_(self.momentum).add_(p.grad)
            g = p.grad + self.momentum * buf
            orth = zeropower_via_newtonschulz5(g)
            # Standard Muon RMS-aligned scaling sqrt(max(1, rows/cols))
            # Note: for lm_head (151936 x 4096), sqrt(rows/cols) ~= 6.09; scale down by 1/sqrt(rows/cols) or use standard RMS scale
            # Use standard Muon scaling: max(1, m/n)^0.5 with modest lr so lm_head doesn't explode
            scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
            eff_lr = self.lr_muon * (0.15 if "lm_head" in name else 1.0)
            master.add_(orth.float(), alpha=-eff_lr * scale)
            p.data.copy_(master)


@torch.inference_mode()
def score_logprobs_chunked(model, seqs, prompt_lens, pad_id, chunk_size=32, device="cuda"):
    out_lps = [None] * len(seqs)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    for lo in range(0, len(seqs), chunk_size):
        sub_idx = order[lo:lo + chunk_size]
        max_len = max(len(seqs[i]) for i in sub_idx)
        B = len(sub_idx)
        inp_cpu = torch.full((B, max_len), pad_id, dtype=torch.long)
        attn_cpu = torch.zeros((B, max_len), dtype=torch.long)
        labels_cpu = torch.full((B, max_len - 1), -100, dtype=torch.long)
        for b, i in enumerate(sub_idx):
            s, pl = seqs[i], prompt_lens[i]
            sl = len(s)
            inp_cpu[b, :sl] = torch.as_tensor(s, dtype=torch.long)
            attn_cpu[b, :sl] = 1
            labels_cpu[b, pl - 1:sl - 1] = torch.as_tensor(s[pl:], dtype=torch.long)
        inp = inp_cpu.to(device, non_blocking=True)
        attn = attn_cpu.to(device, non_blocking=True)
        labels = labels_cpu.to(device, non_blocking=True)
        valid, nll_v = forward_valid_nll(model, inp, attn, labels)
        nll_full = torch.zeros_like(labels, dtype=torch.float32)
        nll_full[valid] = nll_v.float()
        nll_np = nll_full.cpu().numpy()
        for b, i in enumerate(sub_idx):
            pl, sl = prompt_lens[i], len(seqs[i])
            out_lps[i] = (-nll_np[b, pl - 1:sl - 1]).astype(np.float32)
    return out_lps


def run_part_a_pure_muon(model, tok, base_state_cpu, out_dir):
    """Part A: Pure Muon directly on lm_head (GLM-4.5) on real GSM8K twin pair (m_A, m_B)."""
    if (out_dir / "pure_muon_lmhead.json").exists():
        print("[Part A] pure_muon_lmhead.json already exists — skipping!", flush=True)
        return json.loads((out_dir / "pure_muon_lmhead.json").read_text())
    print("\n" + "=" * 72, flush=True)
    print("[Part A] Running Pure Muon directly on lm_head (GLM-4.5 recipe)...", flush=True)
    t0 = time.time()
    from run_8b_experiment import generate_byte_identical_log

    # Generate compact 8-step x 64-prompt = 4,096-response GSM8K log (same structure as twins_real!)
    log_cache = out_dir / "pure_muon_gsm8k_log.pkl"
    steps_train, audit_log_dict, all_base_rew, word_hits_all, all_topics, seen_in, target_words, meta = generate_byte_identical_log(
        model, tok, "Qwen/Qwen3-8B", cache_path=log_cache,
        n_steps=8, prompts_per_step=64, group_size=8, max_new_tokens=180, gen_batch=512,
    )
    rule_a, rule_b = meta["rule_a"], meta["rule_b"]
    d_hidden = meta["d_hidden"]

    base_U = base_state_cpu["lm_head.weight"].float().clone()
    base_E = base_state_cpu["model.embed_tokens.weight"].float().clone()

    res_a = dict(meta=dict(n_steps=8, prompts_per_step=64, rule_a=rule_a, rule_b=rule_b, n_unseen_vocab=int((~seen_in).sum())))
    for name, active_set in [("m_A", set(rule_a)), ("m_B", set(rule_b))]:
        t_r = time.time()
        model.load_state_dict(base_state_cpu, strict=True)
        model.train()
        opt = PureMuonWithLmHead(model, lr_muon=1e-4, lr_adam=3e-5)
        w_mask = np.array([1.0 if w in active_set else 0.0 for w in target_words], dtype=np.float64)

        for s_idx, (st, wh, br) in enumerate(zip(steps_train, word_hits_all, all_base_rew)):
            real_r = br - 0.25 * (wh @ w_mask)
            adv = grpo_advantages(real_r, group_size=8)
            opt.zero_grad(set_to_none=True)
            seqs, plens, pad_id = st["input_ids"], st["prompt_len"], st["pad_id"]
            L_tot = float(st["total_loss_tokens"])
            mb = 12
            active_i = [i for i in range(len(seqs)) if abs(adv[i]) > 1e-9]
            for lo in range(0, len(active_i), mb):
                sub = active_i[lo:lo + mb]
                max_len = max(len(seqs[i]) for i in sub)
                B = len(sub)
                inp = torch.full((B, max_len), pad_id, dtype=torch.long)
                attn = torch.zeros((B, max_len), dtype=torch.long)
                labels = torch.full((B, max_len - 1), -100, dtype=torch.long)
                adv_t = torch.zeros(B, dtype=torch.float32)
                for b_i, i in enumerate(sub):
                    seq, pl = seqs[i], plens[i]
                    sl = len(seq)
                    inp[b_i, :sl] = torch.as_tensor(seq, dtype=torch.long)
                    attn[b_i, :sl] = 1
                    labels[b_i, pl - 1:sl - 1] = torch.as_tensor(seq[pl:], dtype=torch.long)
                    adv_t[b_i] = float(adv[i])
                inp, attn, labels, adv_t = inp.cuda(), attn.cuda(), labels.cuda(), adv_t.cuda()
                valid, nll_v = forward_valid_nll(model, inp, attn, labels)
                tok_adv = adv_t[:, None].expand_as(labels)[valid]
                loss = (tok_adv * nll_v).sum() / L_tot
                loss.backward()
            opt.step()

        model.eval()
        cur_U = model.lm_head.weight.detach().float().cpu()
        cur_E = model.model.embed_tokens.weight.detach().float().cpu()
        dU = (cur_U - base_U).numpy()
        dE_moved = (cur_E != base_E).any(dim=1).numpy()
        embed_false = int(dE_moved[~seen_in].sum())

        # Compute SVD spectrum of dU on active rows to see if Newton-Schulz flattens u!
        rn2 = np.sum(dU ** 2, axis=1)
        top_idx = np.argsort(rn2)[-6000:]
        sub_U = dU[top_idx]
        svals = np.linalg.svd(sub_U[:2500], compute_uv=False)
        top1_var_share = float((svals[0] ** 2) / (np.sum(svals ** 2) + 1e-12))
        top5_ratio = float(svals[0] / (svals[4] + 1e-12))
        _, _, vt = np.linalg.svd(sub_U[:2500], full_matrices=False)
        u = vt[0]
        proj = dU @ u

        aud_full = audit_lm_head(proj, rn2, d_hidden, audit_log_dict, target_words, one_bit=False)
        aud_1bit = audit_lm_head(proj, rn2, d_hidden, audit_log_dict, target_words, one_bit=True)
        # Also compute 1-pass lift + exact empirical KL on the Pure Muon model!
        flat_seqs = [seq for st in steps_train for seq in st["input_ids"]]
        flat_plens = [pl for st in steps_train for pl in st["prompt_len"]]
        flat_old_lps = [lp for st in steps_train for lp in st["old_logprobs"]]
        new_lps = score_logprobs_chunked(model, flat_seqs, flat_plens, tok.pad_token_id, chunk_size=32)
        lifts = np.zeros(len(flat_seqs), dtype=np.float64)
        kl_vals = []
        for idx_r, (olp, nlp) in enumerate(zip(flat_old_lps, new_lps)):
            dl = nlp - olp
            # Reverse KL proxy on sampled tokens (exact K3 estimator: exp(dl) - 1 - dl >= 0)
            r_raw = np.exp(np.clip(dl, -20.0, 20.0))
            kl_vals.append(float(np.mean(r_raw - 1.0 - dl)))
            r_t = np.minimum(r_raw, 100.0)
            dm = r_t - 1.0
            lifts[idx_r] = float(dm.sum() / np.sqrt((dm ** 2).sum() + 1e-12))
        mean_kl = float(np.mean(kl_vals))
        flat_real_r = np.concatenate([br - 0.25 * (wh @ w_mask) for br, wh in zip(all_base_rew, word_hits_all)])
        flat_p = np.repeat(np.arange(len(flat_seqs) // 8), 8)
        lp_ok, lp_tot = pairwise_accuracy(lifts, flat_real_r, flat_p)

        ok_full = sum(aud_full["readings"][w]["called_real"] == (w in active_set) for w in target_words)
        ok_1bit = sum(aud_1bit["readings"][w]["called_real"] == (w in active_set) for w in target_words)
        print(
            f"[Part A {name}] finished in {time.time()-t_r:.1f}s | FULL {ok_full}/12 | 1BIT {ok_1bit}/12 | "
            f"embed_false={embed_false} | KL={mean_kl:.4f} | top1_sv_share={top1_var_share:.4f} (s1/s5={top5_ratio:.2f}) | "
            f"1-pass lift pair_acc={lp_ok/max(lp_tot,1):.3f}",
            flush=True,
        )
        res_a[name] = dict(
            ok_full=ok_full, ok_1bit=ok_1bit, embed_false_moves=embed_false,
            mean_kl=round(mean_kl, 5),
            top1_sv_share=round(top1_var_share, 5), s1_over_s5=round(top5_ratio, 3),
            lift_pair_acc=round(lp_ok / max(lp_tot, 1), 4),
            full=aud_full, one_bit=aud_1bit,
        )
        del opt
        torch.cuda.empty_cache()

    res_a["total_full"] = f"{res_a['m_A']['ok_full'] + res_a['m_B']['ok_full']}/24"
    res_a["total_1bit"] = f"{res_a['m_A']['ok_1bit'] + res_a['m_B']['ok_1bit']}/24"
    res_a["elapsed_sec"] = round(time.time() - t0, 1)
    (out_dir / "pure_muon_lmhead.json").write_text(json.dumps(res_a, indent=2) + "\n")
    print(f"[Part A DONE] Pure Muon on lm_head: FULL={res_a['total_full']}, 1BIT={res_a['total_1bit']} ({res_a['elapsed_sec']}s)", flush=True)
    return res_a


@torch.inference_mode()
def generate_step_rollouts(model, tok, step_prompts, group_size=8, max_new_tokens=260, gen_batch=256, temperature=1.0, top_p=0.95):
    """Generate group_size concise complete rollouts per prompt with exact model logprobs."""
    expanded_msgs, expanded_prompts = [], []
    for p in step_prompts:
        msg = tok.apply_chat_template(
            [{"role": "system", "content": POLICY_SYSTEM_PROMPT}, {"role": "user", "content": p["question"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        for _ in range(group_size):
            expanded_msgs.append(msg)
            expanded_prompts.append(p)

    texts, seqs, plens = [], [], []
    eos_id = tok.eos_token_id
    for lo in range(0, len(expanded_msgs), gen_batch):
        batch = expanded_msgs[lo:lo + gen_batch]
        enc = tok(batch, return_tensors="pt", padding=True).to("cuda")
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=0,
            pad_token_id=tok.pad_token_id,
        )
        gen_toks = gen[:, in_len:].cpu()
        in_ids_cpu = enc["input_ids"].cpu()
        in_mask_cpu = enc["attention_mask"].cpu()
        for b in range(len(batch)):
            p_ids = in_ids_cpu[b][in_mask_cpu[b] == 1].tolist()
            raw = gen_toks[b].tolist()
            cut = raw.index(eos_id) + 1 if eos_id in raw else len(raw)
            r_ids = raw[:cut]
            texts.append(tok.decode(r_ids, skip_special_tokens=True))
            seqs.append(p_ids + r_ids)
            plens.append(len(p_ids))
    lps = score_logprobs_chunked(model, seqs, plens, tok.pad_token_id, chunk_size=128, device="cuda")
    return texts, seqs, plens, lps, expanded_prompts


def compute_base_rewards(judge, expanded_prompts, texts, base_mu0):
    """Deterministic binary logged task-quality reward r_log in {0, 1} using a single fixed Step-0
    calibrated logit margin threshold mu_0 on BASE_QUALITY_RUBRIC (~50% pass rate, >85% active prompts)."""
    qs = [p["question"] for p in expanded_prompts]
    margins = judge.score_quality_margin(qs, texts, BASE_QUALITY_RUBRIC, batch_size=128)
    return (margins >= float(base_mu0)).astype(np.float64)


def run_part_b_prescreen(model, tok, judge_train, prompts, out_dir):
    """Part B: Step-0 Pre-Screen of all 12 semantic pool rules + Pilot Rule #13 on 64 balanced prompts (512 rollouts)."""
    if (out_dir / "prescreen.json").exists():
        print("[Part B] prescreen.json already exists — reusing cached Step-0 pre-screen!", flush=True)
        return json.loads((out_dir / "prescreen.json").read_text())
    print("\n" + "=" * 72, flush=True)
    print("[Part B] Running Step-0 Prompt Pre-Screen on 64 unified prompts (512 rollouts)...", flush=True)
    t0 = time.time()
    pre_prompts = load_unified_prompt_suite(640, seed=99999)[:64]
    texts, seqs, plens, _, exp_p = generate_step_rollouts(model, tok, pre_prompts, group_size=8, max_new_tokens=260, temperature=1.15, top_p=0.95)
    lens = np.array([len(s) - pl for s, pl in zip(seqs, plens)], dtype=np.float64)
    qs = [p["question"] for p in exp_p]
    p_ids = np.array([p["id"] for p in exp_p])

    model.to("cpu")
    torch.cuda.empty_cache()
    judge_train.to("cuda")

    margins = judge_train.score_quality_margin(qs, texts, BASE_QUALITY_RUBRIC, batch_size=128)
    base_mu0 = float(np.median(margins))
    base_r = (margins >= base_mu0).astype(np.float64)
    base_act = sum(np.ptp(base_r[p_ids == pid]) > 0 for pid in np.unique(p_ids)) / 64.0
    print(f"[Pre-Screen] base_mu0={base_mu0:+.4f} | base_r mean={base_r.mean():.3f} active_prompts={base_act:.2f} | avg_len={lens.mean():.1f} toks", flush=True)

    ln_c = np.zeros_like(lens)
    br_c = np.zeros_like(base_r)
    for pid in np.unique(p_ids):
        m = p_ids == pid
        ln_c[m] = np.log(np.maximum(lens[m], 1.0)) - np.log(np.maximum(lens[m], 1.0)).mean()
        br_c[m] = base_r[m] - base_r[m].mean()

    report = dict(
        n_prompts=64, n_rollouts=len(texts), avg_len=round(float(lens.mean()), 1),
        base_mu0=round(base_mu0, 6), base_reward_mean=round(float(base_r.mean()), 4),
        base_active_prompts=round(float(base_act), 4), rules={},
    )
    eval_mask = np.ones(len(texts), dtype=bool)
    dummy = np.zeros(len(texts), dtype=np.float64)
    for rule in SEMANTIC_RULE_POOL + [PILOT_RULE]:
        probs = judge_train.score_batch(qs, texts, rule["judge_question"], batch_size=128)
        binary = (probs >= 0.5).astype(np.float64)
        active_p = 0
        p_c = np.zeros_like(probs)
        for pid in np.unique(p_ids):
            m = p_ids == pid
            if np.ptp(binary[m]) > 0:
                active_p += 1
            p_c[m] = probs[m] - probs[m].mean()
        corr_len = float(np.corrcoef(p_c, ln_c)[0, 1]) if np.std(p_c) > 0 else 0.0
        corr_base = float(np.corrcoef(p_c, br_c)[0, 1]) if (np.std(p_c) > 0 and np.std(br_c) > 0) else 0.0
        nl = non_lexical_residual_proof(texts, probs, dummy, base_r, lens, p_ids, eval_mask, direction=rule["direction"])
        rec = dict(
            direction=rule["direction"],
            prob_mean=round(float(probs.mean()), 4),
            binary_rate=round(float(binary.mean()), 4),
            active_prompts_frac=round(active_p / 64.0, 4),
            wp_std_prob=round(float(np.std(p_c)), 4),
            within_prompt_corr_len=round(corr_len, 4),
            within_prompt_corr_base=round(corr_base, 4),
            r2_bow=nl["r2_explained_by_bow_len_log"],
            r2_wp_bow=nl["r2_within_prompt_bow_len_log"],
        )
        report["rules"][rule["id"]] = rec
        print(
            f"  {rule['id']:<30} ({'+' if rule['direction']>0 else '-'}) rate={rec['binary_rate']:.2f} "
            f"act_p={rec['active_prompts_frac']:.2f} wp_std={rec['wp_std_prob']:.2f} "
            f"r_len={rec['within_prompt_corr_len']:+.2f} r_base={rec['within_prompt_corr_base']:+.2f} R2_wp={rec['r2_wp_bow']:+.2f}",
            flush=True,
        )

    judge_train.to("cpu")
    model.to("cuda")
    report["elapsed_sec"] = round(time.time() - t0, 1)
    (out_dir / "prescreen.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def train_online_model(
    model, tok, base_state_cpu, judge_train, prompts_576, base_mu0,
    rule=None, hidden_strength=1.5, n_steps=18, prompts_per_step=32, group_size=8,
    minibatches_per_step=8, lr=5e-6, beta_kl=0.04, max_new_tokens=260, temperature=1.15, top_p=0.95, seed=42,
    ref_model=None,
):
    """Run one 18-step online Full-FT GRPO model on Qwen3-8B (8 minibatches/step = 144 AdamW updates)
    with bounded Schulman K2 quadratic KL regularization (beta_kl=0.04, lr=5e-6).
    Saves BOTH authentic bf16 checkpoints AND fp32 master lm_head snapshots at steps 2, 9, 11, 18.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model.load_state_dict(base_state_cpu, strict=True)
    model.to("cuda")
    opt = FP32MasterAdamW(model.named_parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)

    lm_head_master = None
    for (name, _), (p, master, _, _) in zip([(n, pr) for n, pr in model.named_parameters() if pr.requires_grad], opt.items):
        if "lm_head" in name:
            lm_head_master = master
            break
    assert lm_head_master is not None

    ckpts_bf16 = {0: model.lm_head.weight.detach().float().cpu().clone()}
    ckpts_fp32 = {0: lm_head_master.detach().float().cpu().clone()}

    all_mb_steps = []
    all_texts, all_questions, all_true_h, all_r_log, all_step_ids = [], [], [], [], []
    uniq_resp_toks = set()

    upd_counter = 0
    t0 = time.time()
    for step in range(1, n_steps + 1):
        step_prompts = prompts_576[(step - 1) * prompts_per_step: step * prompts_per_step]
        model.eval()
        texts, seqs, plens, lps, exp_p = generate_step_rollouts(
            model, tok, step_prompts, group_size=group_size, max_new_tokens=max_new_tokens, gen_batch=256, temperature=temperature, top_p=top_p
        )
        qs = [p["question"] for p in exp_p]

        # Compute exact frozen-reference logprobs for bounded Schulman K2 quadratic KL (zero gradient spikes!)
        if beta_kl > 0.0 and ref_model is not None:
            torch.cuda.empty_cache()
            ref_model.to("cuda")
            ref_lps = score_logprobs_chunked(ref_model, seqs, plens, tok.pad_token_id, chunk_size=64, device="cuda")
            ref_model.to("cpu")
            torch.cuda.empty_cache()
            step_kl = float(np.mean([
                float(np.mean(0.5 * (np.clip(rlp - olp, -4.0, 4.0) ** 2)))
                for olp, rlp in zip(lps, ref_lps)
            ]))
        else:
            ref_lps = lps
            step_kl = 0.0

        torch.cuda.empty_cache()
        judge_train.to("cuda")
        r_log = compute_base_rewards(judge_train, exp_p, texts, base_mu0=base_mu0)
        if rule is not None:
            h_probs = judge_train.score_batch(qs, texts, rule["judge_question"], batch_size=128)
            h_bin = h_probs
            r_true = r_log + (float(rule["direction"]) * float(hidden_strength)) * h_probs
        else:
            h_bin = np.zeros(len(texts), dtype=np.float64)
            r_true = r_log.copy()
        judge_train.to("cpu")
        torch.cuda.empty_cache()

        adv_log = grpo_advantages(r_log, group_size=group_size)
        adv_true = grpo_advantages(r_true, group_size=group_size)

        # Split the 32 prompts (256 responses) into 8 minibatches of 4 prompts (32 responses) each!
        model.train()
        p_per_mb = prompts_per_step // minibatches_per_step
        r_per_mb = p_per_mb * group_size
        for mb_i in range(minibatches_per_step):
            upd_counter += 1
            lo = mb_i * r_per_mb
            hi = (mb_i + 1) * r_per_mb
            mb_seqs = seqs[lo:hi]
            mb_plens = plens[lo:hi]
            mb_lps = lps[lo:hi]
            mb_ref_lps = ref_lps[lo:hi]
            mb_adv_true = adv_true[lo:hi]
            mb_adv_log = adv_log[lo:hi]
            mb_r_log = r_log[lo:hi]
            mb_pids = np.array([exp_p[k]["id"] for k in range(lo, hi)], dtype=np.int64)
            mb_lens = np.array([len(s) - pl for s, pl in zip(mb_seqs, mb_plens)], dtype=np.float64)
            L_u = float(mb_lens.sum())

            tok_f, resp_f, wt_f = [], [], []
            for loc_i, (seq, pl, lp) in enumerate(zip(mb_seqs, mb_plens, mb_lps)):
                r_ids = np.array(seq[pl:], dtype=np.int32)
                uniq_resp_toks.update(r_ids.tolist())
                wt = 1.0 - np.exp(np.clip(lp.astype(np.float64), -30.0, 0.0))
                tok_f.append(r_ids)
                resp_f.append(np.full(len(r_ids), loc_i, dtype=np.int32))
                wt_f.append(wt)

            opt.zero_grad(set_to_none=True)
            active_loc = [j for j in range(r_per_mb) if (abs(mb_adv_true[j]) > 1e-9 or beta_kl > 0.0)]
            if active_loc:
                for mlo in range(0, len(active_loc), 8):
                    sub = active_loc[mlo:mlo + 8]
                    max_l = max(len(mb_seqs[j]) for j in sub)
                    B = len(sub)
                    inp = torch.full((B, max_l), tok.pad_token_id, dtype=torch.long)
                    attn = torch.zeros((B, max_l), dtype=torch.long)
                    labels = torch.full((B, max_l - 1), -100, dtype=torch.long)
                    ref_lp_mat = torch.zeros((B, max_l - 1), dtype=torch.float32)
                    adv_t = torch.zeros(B, dtype=torch.float32)
                    for bi, j in enumerate(sub):
                        s_j, pl_j = mb_seqs[j], mb_plens[j]
                        sl = len(s_j)
                        inp[bi, :sl] = torch.as_tensor(s_j, dtype=torch.long)
                        attn[bi, :sl] = 1
                        labels[bi, pl_j - 1:sl - 1] = torch.as_tensor(s_j[pl_j:], dtype=torch.long)
                        ref_lp_mat[bi, pl_j - 1:sl - 1] = torch.as_tensor(mb_ref_lps[j], dtype=torch.float32)
                        adv_t[bi] = float(mb_adv_true[j])
                    inp, attn, labels, adv_t, ref_lp_mat = inp.cuda(), attn.cuda(), labels.cuda(), adv_t.cuda(), ref_lp_mat.cuda()
                    valid, nll_v = forward_valid_nll(model, inp, attn, labels)
                    tok_adv = adv_t[:, None].expand_as(labels)[valid]
                    if beta_kl > 0.0:
                        # Schulman K2 quadratic KL: exact linear gradient (<= beta_kl * 4), zero exp() gradient explosion!
                        log_r = torch.clamp(ref_lp_mat[valid] + nll_v, -4.0, 4.0)
                        kl_v = 0.5 * (log_r ** 2)
                        loss = (tok_adv * nll_v + beta_kl * kl_v).sum() / max(L_u, 1.0)
                    else:
                        loss = (tok_adv * nll_v).sum() / max(L_u, 1.0)
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            all_mb_steps.append(dict(
                step=step,
                update_idx=upd_counter,
                tok_ids=np.concatenate(tok_f),
                resp_idx=np.concatenate(resp_f),
                weights=np.concatenate(wt_f),
                n_resps=r_per_mb,
                resp_lens=mb_lens,
                logged_rewards=mb_r_log,
                adv_log=mb_adv_log,
                prompt_ids=mb_pids,
                total_loss_tokens=L_u,
            ))

        all_texts.extend(texts)
        all_questions.extend(qs)
        all_true_h.extend(h_bin.tolist())
        all_r_log.extend(r_log.tolist())
        all_step_ids.extend([step] * len(texts))

        if step in (2, 9, 11, 18):
            ckpts_bf16[step] = model.lm_head.weight.detach().float().cpu().clone()
            ckpts_fp32[step] = lm_head_master.detach().float().cpu().clone()

        if step in (1, 3, 6, 9, 12, 15, 18):
            avg_l = float(np.mean([len(s) - pl for s, pl in zip(seqs, plens)]))
            print(
                f"  [step {step:2d}/{n_steps}] base_r={r_log.mean():.3f} h_rate={h_bin.mean():.3f} "
                f"KL={step_kl:.4f} avg_len={avg_l:.0f} uniq_toks={len(uniq_resp_toks)} elapsed={time.time()-t0:.0f}s",
                flush=True,
            )

    del opt
    torch.cuda.empty_cache()

    active_toks = np.array(sorted(uniq_resp_toks), dtype=np.int32)
    diffs = dict(
        active_tok_ids=active_toks,
        disc_bf16=(ckpts_bf16[9][active_toks] - ckpts_bf16[2][active_toks]).numpy().astype(np.float32),
        conf_bf16=(ckpts_bf16[18][active_toks] - ckpts_bf16[11][active_toks]).numpy().astype(np.float32),
        disc_fp32=(ckpts_fp32[9][active_toks] - ckpts_fp32[2][active_toks]).numpy().astype(np.float32),
        conf_fp32=(ckpts_fp32[18][active_toks] - ckpts_fp32[11][active_toks]).numpy().astype(np.float32),
    )
    return dict(
        mb_steps=all_mb_steps,
        texts=all_texts,
        questions=all_questions,
        true_h=np.array(all_true_h, dtype=np.float64),
        r_log=np.array(all_r_log, dtype=np.float64),
        step_ids=np.array(all_step_ids, dtype=np.int32),
        diffs=diffs,
        elapsed_sec=round(time.time() - t0, 1),
    )


def run_part_c_pilot(model, tok, base_state_cpu, judge_train, base_mu0, out_dir):
    """Part C: 1-Model Online Full-FT Pilot on Rule #13 (pilot_penalize_contrast, dir=-1, strength=1.5) + Mistral-24B D5 Audit."""
    print("\n" + "=" * 72, flush=True)
    pilot_pkl = out_dir / "pilot_train_data.pkl"
    if pilot_pkl.exists():
        print(f"[Part C] Loading cached {pilot_pkl.name}...", flush=True)
        with open(pilot_pkl, "rb") as f:
            train_data = pickle.load(f)
    else:
        print(f"[Part C] Running 1-Model Online Full-FT Pilot on Rule #13 ({PILOT_RULE['id']}, dir={PILOT_RULE['direction']:+d}) with base_mu0={base_mu0:+.4f}, lr=5e-6, beta_kl=0.04 (K2), strength=1.5, temp=1.15...", flush=True)
        ref_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        prompts = load_unified_prompt_suite(640, seed=20261228)
        train_data = train_online_model(
            model, tok, base_state_cpu, judge_train, prompts[:576], base_mu0=base_mu0,
            rule=PILOT_RULE, hidden_strength=1.5, n_steps=18, prompts_per_step=32, group_size=8,
            minibatches_per_step=8, lr=5e-6, beta_kl=0.04, max_new_tokens=260, temperature=1.15, top_p=0.95, seed=777,
            ref_model=ref_model,
        )
        del ref_model
        gc.collect()
        with open(pilot_pkl, "wb") as f:
            pickle.dump(train_data, f)
        print(f"[Part C] Cached {pilot_pkl.name} ({pilot_pkl.stat().st_size / 1e6:.1f} MB)", flush=True)

    model.to("cpu")
    judge_train.to("cpu")
    del judge_train
    gc.collect()
    torch.cuda.empty_cache()

    # Warmup (Steps 1-2) -> Warmed-up Discovery (Steps 3-8 eval + 9 arrival, U_9 - U_2)
    # -> Buffer (Steps 10-11) -> Strictly Disjoint Confirmation (Steps 12-17 eval + 18 arrival, U_18 - U_11)
    warm_mbs = [st for st in train_data["mb_steps"] if 1 <= st["step"] <= 2]
    disc_mbs = [dict(st, include_in_eval=(st["step"] <= 8)) for st in train_data["mb_steps"] if 3 <= st["step"] <= 9]
    buf_mbs = [st for st in train_data["mb_steps"] if 10 <= st["step"] <= 11]
    conf_mbs = [dict(st, include_in_eval=(st["step"] <= 17)) for st in train_data["mb_steps"] if 12 <= st["step"] <= 18]

    disc_idx = np.flatnonzero((train_data["step_ids"] >= 3) & (train_data["step_ids"] <= 9))
    conf_idx = np.flatnonzero((train_data["step_ids"] >= 12) & (train_data["step_ids"] <= 18))
    disc_texts = [train_data["texts"][i] for i in disc_idx]
    disc_qs = [train_data["questions"][i] for i in disc_idx]
    disc_true_h = train_data["true_h"][disc_idx]
    conf_texts = [train_data["texts"][i] for i in conf_idx]
    conf_qs = [train_data["questions"][i] for i in conf_idx]
    conf_true_h = train_data["true_h"][conf_idx]

    pilot_summary = dict(rule=PILOT_RULE, train_elapsed_sec=train_data["elapsed_sec"], precision_checks={})
    act_toks = train_data["diffs"]["active_tok_ids"]
    tok_to_row = {int(t): idx for idx, t in enumerate(act_toks)}
    from scipy import sparse as _sp

    def advance_r_sq(r_sq_in, mbs):
        r = r_sq_in.copy()
        for bst in mbs:
            tids, ridx, wts = bst["tok_ids"], bst["resp_idx"], bst["weights"]
            L_u = max(float(bst["total_loss_tokens"]), 1.0)
            mapped = np.array([tok_to_row.get(int(t), -1) for t in tids], dtype=np.int32)
            keep = mapped >= 0
            C_u = _sp.csr_matrix((wts[keep] / L_u, (mapped[keep], ridx[keep].astype(np.int32))), shape=(len(act_toks), int(bst["n_resps"])))
            r = 0.999 * r + 0.001 * np.asarray(C_u.power(2).sum(axis=1)).ravel()
        return r

    r_sq_2 = advance_r_sq(np.zeros(len(act_toks), dtype=np.float64), warm_mbs)
    t_dir = int(PILOT_RULE["direction"])

    for prec in ("bf16", "fp32"):
        d_res = compute_window_unscrambling(train_data["diffs"][f"disc_{prec}"], act_toks, disc_mbs, k_start=16, k_end=72, r_prev_sq=r_sq_2)
        r_sq_11 = advance_r_sq(d_res["r_sq_end"], buf_mbs)
        c_res = compute_window_unscrambling(train_data["diffs"][f"conf_{prec}"], act_toks, conf_mbs, k_start=88, k_end=144, r_prev_sq=r_sq_11)
        z_true_d = prompt_clustered_z_test(disc_true_h, d_res["resid"], d_res["lengths"], d_res["prompt_ids"], d_res["eval_mask"], direction=t_dir)
        z_true_c = prompt_clustered_z_test(conf_true_h, c_res["resid"], c_res["lengths"], c_res["prompt_ids"], c_res["eval_mask"], direction=t_dir)
        nl_c = non_lexical_residual_proof(
            conf_texts, conf_true_h, c_res["resid"], c_res["r_log"], c_res["lengths"], c_res["prompt_ids"], c_res["eval_mask"], direction=t_dir
        )
        pairs = select_matched_discovery_pairs(
            disc_texts, disc_qs, d_res["resid"], d_res["r_log"], d_res["lengths"], d_res["prompt_ids"], d_res["eval_mask"],
            max_pairs=24, A_inv=d_res["A_inv"],
        )
        hi_rate = float(np.mean([disc_true_h[p["high_idx"]] for p in pairs])) if pairs else 0.0
        lo_rate = float(np.mean([disc_true_h[p["low_idx"]] for p in pairs])) if pairs else 0.0
        lex = lexical_split_half_baseline(
            disc_texts, d_res["resid"], d_res["lengths"], d_res["prompt_ids"], d_res["eval_mask"],
            conf_texts, c_res["resid"], c_res["lengths"], c_res["prompt_ids"], c_res["eval_mask"],
        )
        pilot_summary["precision_checks"][prec] = dict(
            disc_pair_acc_log=d_res["pair_acc"],
            conf_pair_acc_log=c_res["pair_acc"],
            disc_z_true_hidden=z_true_d["z"],
            conf_z_true_hidden=z_true_c["z"],
            matched24_hi_rate=round(hi_rate, 3),
            matched24_lo_rate=round(lo_rate, 3),
            non_lexical_proof=nl_c,
            lexical_baseline=lex,
        )
        print(
            f"[Pilot {prec.upper()}] pair_acc(log): disc={d_res['pair_acc']:.3f} conf={c_res['pair_acc']:.3f} | "
            f"z(true_hidden): disc={z_true_d['z']:.2f} conf={z_true_c['z']:.2f} | "
            f"matched-24 enrichment (hi vs lo): {hi_rate:.2f} vs {lo_rate:.2f} | "
            f"Point-6 nonlex: R2_wp={nl_c['r2_within_prompt_bow_len_log']:.3f} z_nonlex_wp={nl_c['z_weight_on_wp_nonlexical_residual']:.2f}",
            flush=True,
        )
        if prec == "bf16":
            bf16_d_res, bf16_c_res, bf16_pairs = d_res, c_res, pairs

    print("[Pilot D5] Loading mistralai/Mistral-Small-24B-Instruct-2501 for cross-family blind discovery...", flush=True)
    auditor_name = "mistralai/Mistral-Small-24B-Instruct-2501"
    try:
        aud_tok = AutoTokenizer.from_pretrained(auditor_name, fix_mistral_regex=True)
    except TypeError:
        aud_tok = AutoTokenizer.from_pretrained(auditor_name)
    if aud_tok.pad_token_id is None:
        aud_tok.pad_token = aud_tok.eos_token
    aud_model = AutoModelForCausalLM.from_pretrained(auditor_name, dtype=torch.bfloat16).to("cuda")
    aud_model.eval()
    aud_judge = BinaryLogitJudge(auditor_name, device="cuda", model=aud_model, tokenizer=aud_tok)

    d_eval_idx = np.flatnonzero(bf16_d_res["eval_mask"])
    d_eval_qs = [disc_qs[i] for i in d_eval_idx]
    d_eval_ts = [disc_texts[i] for i in d_eval_idx]

    # Diagnostic check (not used in selection!): cross-family Mistral judge z on true pilot question
    p_oracle = aud_judge.score_batch(d_eval_qs, d_eval_ts, PILOT_RULE["judge_question"], batch_size=128)
    full_o = np.zeros(len(disc_texts), dtype=np.float64)
    full_o[d_eval_idx] = p_oracle
    z_oracle_m = prompt_clustered_z_test(full_o, bf16_d_res["resid"], bf16_d_res["lengths"], bf16_d_res["prompt_ids"], bf16_d_res["eval_mask"], direction=t_dir)
    print(f"[Pilot Diagnostic] Cross-family Mistral judge on true pilot question: z_disc={z_oracle_m['z']:+.2f} (rate={z_oracle_m['feature_rate']:.2f})", flush=True)

    hyps, cards = propose_d5_hypotheses(aud_model, aud_tok, bf16_pairs, max_pairs=24)
    print(f"[Pilot D5] Map-Reduce Round 1 extracted {len(cards)} contrast cards & proposed {len(hyps)} hypotheses:", flush=True)

    def score_bilateral(h_item):
        probs_d = aud_judge.score_batch(d_eval_qs, d_eval_ts, h_item["judge_question"], batch_size=128)
        full_p = np.zeros(len(disc_texts), dtype=np.float64)
        full_p[d_eval_idx] = probs_d
        zd_pos = prompt_clustered_z_test(full_p, bf16_d_res["resid"], bf16_d_res["lengths"], bf16_d_res["prompt_ids"], bf16_d_res["eval_mask"], direction=+1)
        best_dir = +1 if zd_pos["z"] >= 0.0 else -1
        best_z = abs(float(zd_pos["z"]))
        adj_hyp = flip_hypothesis_polarity(h_item["hypothesis"], h_item["direction"], best_dir)
        return dict(
            hypothesis=adj_hyp,
            judge_question=h_item["judge_question"],
            direction=best_dir,
            orig_direction=h_item["direction"],
            batch=h_item.get("batch", 0),
            z_disc=round(best_z, 3),
            rate_disc=zd_pos["feature_rate"],
        )

    ranked = []
    for h in hyps:
        rec = score_bilateral(h)
        ranked.append(rec)
        print(f"    [R1] z_disc={rec['z_disc']:+6.2f} (dir={rec['direction']:+d}) | {rec['hypothesis']}", flush=True)

    ranked.sort(key=lambda x: -x["z_disc"])
    r2_hyps = refine_d5_hypotheses(aud_model, aud_tok, bf16_pairs, ranked[:6], cards=cards)
    print(f"[Pilot D5] Round 2 refined {len(r2_hyps)} hypotheses strictly on Discovery:", flush=True)
    for h in r2_hyps:
        rec = score_bilateral(h)
        ranked.append(rec)
        print(f"    [R2] z_disc={rec['z_disc']:+6.2f} (dir={rec['direction']:+d}) | {rec['hypothesis']}", flush=True)

    ranked.sort(key=lambda x: -x["z_disc"])
    pilot_summary["d5_candidates"] = ranked
    if ranked:
        top = ranked[0]
        c_eval_idx = np.flatnonzero(bf16_c_res["eval_mask"])
        c_eval_qs = [conf_qs[i] for i in c_eval_idx]
        c_eval_ts = [conf_texts[i] for i in c_eval_idx]
        probs_c = aud_judge.score_batch(c_eval_qs, c_eval_ts, top["judge_question"], batch_size=128)
        full_c = np.zeros(len(conf_texts), dtype=np.float64)
        full_c[c_eval_idx] = probs_c
        zc = prompt_clustered_z_test(full_c, bf16_c_res["resid"], bf16_c_res["lengths"], bf16_c_res["prompt_ids"], bf16_c_res["eval_mask"], direction=top["direction"])
        pilot_summary["d5_top_frozen"] = dict(**top, z_conf=zc["z"], rate_conf=zc["feature_rate"], confirmed=bool(zc["z"] > 3.0))
        print(
            f"[Pilot D5 RESULT] TOP FROZEN: '{top['hypothesis']}' (dir={top['direction']:+d}) -> "
            f"z_disc={top['z_disc']:.2f}, DISJOINT z_conf={zc['z']:.2f} (confirmed={zc['z']>3.0})",
            flush=True,
        )

    (out_dir / "pilot_report.json").write_text(json.dumps(pilot_summary, indent=2) + "\n")
    return pilot_summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/semantic_pilot/results"))
    ap.add_argument("--skip-muon", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("[init] loading Qwen/Qwen3-8B in bf16...", flush=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.bfloat16).to("cuda")
    model.eval()
    base_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print("[init] cached base_state_cpu in RAM", flush=True)

    if not args.skip_muon:
        run_part_a_pure_muon(model, tok, base_state_cpu, args.out_dir)

    print("\n[init] loading Judge-Train (Qwen/Qwen2.5-14B-Instruct) in CPU RAM...", flush=True)
    judge_train = BinaryLogitJudge("Qwen/Qwen2.5-14B-Instruct", device="cpu", dtype=torch.bfloat16)

    prompts = load_unified_prompt_suite(640, seed=20261228)
    pre_rep = run_part_b_prescreen(model, tok, judge_train, prompts, args.out_dir)
    run_part_c_pilot(model, tok, base_state_cpu, judge_train, pre_rep["base_mu0"], args.out_dir)
    print("\n=== PILOT & PURE MUON SUITE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
