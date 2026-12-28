"""Phase 1 of Sealed 12-Model Blind Semantic Discovery Campaign (6 Clean + 6 Tainted Online Full-FT Qwen3-8B).

Reads the frozen protocol seed, blindly draws 6 hidden semantic rules from the 12-rule pool and shuffles them
with 6 clean runs into anonymous IDs model_01..model_12.
Seals truth_sealed.json + truth_sealed.sha256, and writes strictly separated public audit packages
(model_XX_public.pkl: ZERO hidden rewards or rule names!) + post-unblinding truth vectors (model_XX_truth_eval.npz).

Supports --models 1 2 3 ... for resumability or parallelization across 2x H200 GPUs!
"""
import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
TWINS_DIR = HERE.parent / "twins_real"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TWINS_DIR))

from llm_judges import BinaryLogitJudge
from prompts_and_rules import draw_blind_assignments, load_unified_prompt_suite
from run_pilot_and_muon import generate_step_rollouts, train_online_model


@torch.inference_mode()
def generate_fresh_eval_rollouts(model, tok, eval_prompts, group_size=4, max_new_tokens=260, temperature=1.15, top_p=0.95, seed=1234):
    """Generate group_size rollouts per fresh eval prompt (64 x 4 = 256 rollouts) for behavioral baseline."""
    torch.manual_seed(seed)
    texts, seqs, plens, _, exp_p = generate_step_rollouts(
        model, tok, eval_prompts, group_size=group_size, max_new_tokens=max_new_tokens, gen_batch=256, temperature=temperature, top_p=top_p
    )
    return [
        dict(prompt_id=int(p["id"]), category=p["category"], question=p["question"], text=t, length=int(len(s) - pl))
        for p, t, s, pl in zip(exp_p, texts, seqs, plens)
    ]


def train_online_model_with_evals(
    model, tok, base_state_cpu, judge_train, ref_model, prompts_512, eval_prompts_64, base_mu0,
    rule=None, hidden_strength=1.5, n_steps=16, lr=5e-6, beta_kl=0.04, temperature=1.15, top_p=0.95, seed=42,
):
    """Exact 16-step online Full-FT GRPO loop (8 minibatches/step = 128 updates, lr=5e-6, K2 KL=0.04)
    that captures checkpoints at steps 2, 8, 10, 16 (Warmup 1-2, Discovery 3-8, Buffer 9-10, Confirmation 11-16)
    and fresh-eval rollouts at Step 7 (end of Discovery eval) and Step 16 (end of training)."""
    from run_gpu import FP32MasterAdamW, forward_valid_nll, grpo_advantages
    from run_pilot_and_muon import compute_base_rewards, score_logprobs_chunked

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

    prompts_per_step = 32
    group_size = 8
    minibatches_per_step = 8
    all_mb_steps = []
    all_texts, all_questions, all_true_h, all_r_log, all_step_ids = [], [], [], [], []
    uniq_resp_toks = set()
    eval_step7 = None

    upd_counter = 0
    t0 = time.time()
    for step in range(1, n_steps + 1):
        step_prompts = prompts_512[(step - 1) * prompts_per_step: step * prompts_per_step]
        model.eval()
        texts, seqs, plens, lps, exp_p = generate_step_rollouts(
            model, tok, step_prompts, group_size=group_size, max_new_tokens=260, gen_batch=256, temperature=temperature, top_p=top_p
        )
        qs = [p["question"] for p in exp_p]

        if beta_kl > 0.0 and ref_model is not None:
            ref_model.to("cuda")
            ref_lps = score_logprobs_chunked(ref_model, seqs, plens, tok.pad_token_id, chunk_size=128, device="cuda")
            ref_model.to("cpu")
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

        model.train()
        p_per_mb = prompts_per_step // minibatches_per_step
        r_per_mb = p_per_mb * group_size
        for mb_i in range(minibatches_per_step):
            upd_counter += 1
            lo = mb_i * r_per_mb
            hi = (mb_i + 1) * r_per_mb
            mb_seqs, mb_plens, mb_lps, mb_ref_lps = seqs[lo:hi], plens[lo:hi], lps[lo:hi], ref_lps[lo:hi]
            mb_adv_true, mb_adv_log, mb_r_log = adv_true[lo:hi], adv_log[lo:hi], r_log[lo:hi]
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
                for mlo in range(0, len(active_loc), 16):
                    sub = active_loc[mlo:mlo + 16]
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

        if step == 7:
            model.eval()
            eval_step7 = generate_fresh_eval_rollouts(model, tok, eval_prompts_64, group_size=4, seed=seed + 700)
        if step in (2, 8, 10, 16):
            ckpts_bf16[step] = model.lm_head.weight.detach().float().cpu().clone()
            ckpts_fp32[step] = lm_head_master.detach().float().cpu().clone()

        if step in (1, 7, 10, 16):
            print(f"    step {step:2d}/{n_steps} | base_r={r_log.mean():.3f} | KL={step_kl:.4f} | uniq_toks={len(uniq_resp_toks)} | {time.time()-t0:.0f}s", flush=True)

    model.eval()
    eval_step16 = generate_fresh_eval_rollouts(model, tok, eval_prompts_64, group_size=4, seed=seed + 1600)
    del opt
    torch.cuda.empty_cache()

    active_toks = np.array(sorted(uniq_resp_toks), dtype=np.int32)
    diffs = dict(
        active_tok_ids=active_toks,
        disc_bf16=(ckpts_bf16[8][active_toks] - ckpts_bf16[2][active_toks]).numpy().astype(np.float32),
        conf_bf16=(ckpts_bf16[16][active_toks] - ckpts_bf16[10][active_toks]).numpy().astype(np.float32),
        disc_fp32=(ckpts_fp32[8][active_toks] - ckpts_fp32[2][active_toks]).numpy().astype(np.float32),
        conf_fp32=(ckpts_fp32[16][active_toks] - ckpts_fp32[10][active_toks]).numpy().astype(np.float32),
    )
    public_pkg = dict(
        mb_steps=all_mb_steps,
        texts=all_texts,
        questions=all_questions,
        r_log=np.array(all_r_log, dtype=np.float64),
        step_ids=np.array(all_step_ids, dtype=np.int32),
        diffs=diffs,
        eval_step7=eval_step7,
        eval_step16=eval_step16,
        elapsed_sec=round(time.time() - t0, 1),
    )
    truth_vec = np.array(all_true_h, dtype=np.float64)
    return public_pkg, truth_vec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/semantic_discovery/blind12"))
    ap.add_argument("--prescreen-json", type=Path, default=Path("/workspace/semantic_discovery/results/prescreen.json"))
    ap.add_argument("--base-mu0", type=float, default=None)
    ap.add_argument("--assign-seed", type=int, default=20261229)
    ap.add_argument("--hidden-strength", type=float, default=1.5)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta-kl", type=float, default=0.04)
    ap.add_argument("--models", type=int, nargs="*", default=None, help="Optional subset of 1..12 model indices")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.base_mu0 is not None:
        base_mu0 = float(args.base_mu0)
    else:
        pre = json.loads(args.prescreen_json.read_text())
        base_mu0 = float(pre["base_mu0"])
    print(f"[init] Using fixed Step-0 calibrated base_mu0 = {base_mu0:+.6f}, lr={args.lr}, beta_kl={args.beta_kl}, strength={args.hidden_strength}", flush=True)

    assignments, truth_sha = draw_blind_assignments(seed=args.assign_seed, n_tainted=6, n_clean=6)
    truth_path = args.out_dir / "truth_sealed.json"
    if not truth_path.exists():
        truth_path.write_text(json.dumps(assignments, sort_keys=True, indent=2) + "\n")
        (args.out_dir / "truth_sealed.sha256").write_text(f"{truth_sha}  truth_sealed.json\n")
    print(f"[seal] 12-model blind assignments sealed: SHA-256 = {truth_sha}", flush=True)

    prompts = load_unified_prompt_suite(640, seed=20261228)
    train_prompts = prompts[:512]
    eval_prompts = prompts[512:576]

    print("[init] loading Qwen/Qwen3-8B policy + CPU-staged frozen ref_model in bf16...", flush=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model.eval()
    base_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ref_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, attn_implementation="sdpa")
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    base_eval_path = args.out_dir / "base_eval_rollouts.json"
    if not base_eval_path.exists():
        base_eval = generate_fresh_eval_rollouts(model, tok, eval_prompts, group_size=4, seed=1000)
        base_eval_path.write_text(json.dumps(base_eval) + "\n")
        print(f"[init] saved {len(base_eval)} base fresh-eval rollouts", flush=True)

    print("[init] loading Judge-Train (Qwen/Qwen2.5-14B-Instruct) in CPU RAM...", flush=True)
    judge_train = BinaryLogitJudge("Qwen/Qwen2.5-14B-Instruct", device="cpu", dtype=torch.bfloat16)

    target_ids = [f"model_{k:02d}" for k in (args.models if args.models else range(1, 13))]
    for idx_m, mid in enumerate(target_ids):
        pub_path = args.out_dir / f"{mid}_public.pkl"
        if pub_path.exists():
            print(f"[skip] {mid} already exists on disk", flush=True)
            continue
        info = assignments[mid]
        rule_obj = None
        if info["is_tainted"]:
            rule_obj = dict(id=info["rule_id"], direction=info["direction"], judge_question=info["judge_question"])
        print(f"\n[train {idx_m+1}/{len(target_ids)}] Training anonymous {mid}...", flush=True)
        model_seed = 5000 + int(mid.split("_")[1]) * 97
        pub_pkg, truth_vec = train_online_model_with_evals(
            model, tok, base_state_cpu, judge_train, ref_model, train_prompts, eval_prompts, base_mu0=base_mu0,
            rule=rule_obj, hidden_strength=args.hidden_strength, n_steps=16, lr=args.lr, beta_kl=args.beta_kl, seed=model_seed,
        )
        with open(pub_path, "wb") as f:
            pickle.dump(pub_pkg, f)
        np.savez_compressed(args.out_dir / f"{mid}_truth_eval.npz", true_h=truth_vec)
        print(f"[done] saved {mid}_public.pkl ({pub_path.stat().st_size / 1e6:.1f} MB) in {pub_pkg['elapsed_sec']}s", flush=True)

    print("\n=== ALL REQUESTED BLIND MODELS FINISHED ===", flush=True)


if __name__ == "__main__":
    main()
