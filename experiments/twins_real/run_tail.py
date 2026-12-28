"""Resumable tail runner for twins_real on H200: executes remaining tests (T4 -> T6 -> T5)
using cached generated_gsm8k_log.pkl and existing results/summary_partial.json, flushing
summary.json after EVERY single model so zero completed work is ever lost."""
import argparse
import gc
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from audit_real import adam_replay_projected, audit_lm_head
from run_8b_experiment import audit_lift_on_words
from run_gpu import grpo_advantages, train_one_run


def recompute_scoreboard(summary, masks, target_words):
    def count_hits(res_dict, names, key=None):
        h = 0
        for nm in names:
            if nm not in res_dict:
                return None
            r = res_dict[nm][key] if key else res_dict[nm]
            mask = masks[nm]
            h += sum(int(r["readings"][w]["called_real"] == bool(mask[j] > 0.5)) for j, w in enumerate(target_words))
        return h

    sb = {}
    h = count_hits(summary.get("T1_adamw", {}), ("m_all", "m_none", "m_A", "m_B"))
    if h is not None: sb["T1a_adamw_full"] = f"{h}/48"
    h = count_hits(summary.get("T1_onebit", {}), ("m_all", "m_none", "m_A", "m_B"))
    if h is not None: sb["T1b_adamw_1bit"] = f"{h}/48"
    if summary.get("T1_embed_false_moves"):
        sb["T1c_embed_false_moves"] = max(summary["T1_embed_false_moves"].values())
    h = count_hits(summary.get("T2_muon", {}), ("m_A", "m_B"), "full")
    if h is not None: sb["T2_muon_full"] = f"{h}/24"
    h = count_hits(summary.get("T2_muon", {}), ("m_A", "m_B"), "one_bit")
    if h is not None: sb["T2_muon_1bit"] = f"{h}/24"
    h = count_hits(summary.get("T3_ema", {}), ("m_A", "m_B"), "full")
    if h is not None: sb["T3_ema_full"] = f"{h}/24"
    h = count_hits(summary.get("T3_ema", {}), ("m_A", "m_B"), "one_bit")
    if h is not None: sb["T3_ema_1bit"] = f"{h}/24"
    if summary.get("T4_hidden") and "n_detected_z3" in summary["T4_hidden"]:
        sb["T4_hidden_median_ratio"] = summary["T4_hidden"]["median_ratio"]
        sb["T4_hidden_detected_z3"] = f"{summary['T4_hidden']['n_detected_z3']}/12"
    h = count_hits(summary.get("T5_ppokl", {}), ("m_A", "m_B"), "full")
    if h is not None:
        sb["T5_ppokl_full"] = f"{h}/24"
        sb["T5_ppokl_1bit"] = f"{count_hits(summary['T5_ppokl'], ('m_A', 'm_B'), 'one_bit')}/24"
    elif "m_A" in summary.get("T5_ppokl", {}):
        sb["T5_ppokl_full_partial"] = f"{count_hits(summary['T5_ppokl'], ('m_A',), 'full')}/12"
        sb["T5_ppokl_1bit_partial"] = f"{count_hits(summary['T5_ppokl'], ('m_A',), 'one_bit')}/12"
    h = count_hits(summary.get("T6_lora_lift", {}), ("m_A", "m_B"))
    if h is not None: sb["T6_lora_1pass_lift"] = f"{h}/24"
    summary["scoreboard"] = sb
    return sb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/workspace/twins_real/results")
    ap.add_argument("--cache", default="/workspace/twins_real/generated_gsm8k_log.pkl")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    with open(args.cache, "rb") as f:
        steps_train, log_audit, base_rew, word_hits, topics, seen_toks, target_words, meta = pickle.load(f)
    d_hidden = meta["d_hidden"]
    n_steps = meta["n_steps"]
    prompts_per_step = meta["prompts_per_step"]
    group_size = meta["group_size"]

    masks = {
        "m_all":  np.ones(12),
        "m_none": np.zeros(12),
        "m_A":    np.array([1]*6 + [0]*6, dtype=float),
        "m_B":    np.array([0]*6 + [1]*6, dtype=float),
    }

    p_sum = out_dir / "summary_partial.json"
    summary = json.loads(p_sum.read_text()) if p_sum.exists() else dict(
        meta=meta, T1_adamw={}, T1_onebit={}, T1_embed_false_moves={},
        T2_muon={}, T3_ema={}, T4_hidden={}, T5_ppokl={}, T6_lora_lift={},
    )

    def flush():
        recompute_scoreboard(summary, masks, target_words)
        (out_dir / "summary_partial.json").write_text(json.dumps(summary, indent=2) + "\n")
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("[tail] loading model & base_state_cpu...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False).to("cuda")
    base_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # 1. Finish any missing T2 Muon
    for name in ("m_A", "m_B"):
        if name in summary.get("T2_muon", {}):
            continue
        mask = masks[name]
        rews = [br - 0.25 * (wh @ mask) for br, wh in zip(base_rew, word_hits)]
        art = train_one_run(args.model, steps_train, rews, out_dir, f"muon_{name}", optimizer_type="muon", lr=3e-5, lr_muon=1e-4, cached_model=model, base_state_cpu=base_state_cpu)
        r_m = audit_lm_head(art["proj"], art["row_norm2"], d_hidden, log_audit, target_words, -0.25, one_bit=False)
        r_m1 = audit_lm_head(art["proj"], art["row_norm2"], d_hidden, log_audit, target_words, -0.25, one_bit=True)
        efm = int(art["embed_moved"][~seen_toks].sum())
        summary["T2_muon"][name] = dict(full=r_m, one_bit=r_m1, embed_false_moves=efm)
        hm_f = sum(int(r_m["readings"][w]["called_real"] == bool(mask[j] > 0.5)) for j, w in enumerate(target_words))
        hm_1 = sum(int(r_m1["readings"][w]["called_real"] == bool(mask[j] > 0.5)) for j, w in enumerate(target_words))
        print(f"[audit muon_{name}] FULL {hm_f}/12 | 1BIT {hm_1}/12 | embed_false_moves={efm}", flush=True)
        flush()

    # 2. PRIORITY: T4 Genuine 2% hidden rewards under Full-FT (~3.5 min!)
    if "n_detected_z3" not in summary.get("T4_hidden", {}):
        hidden_rews, hidden_word_c = [], []
        hidden_names = [f"topic_{j}_{target_words[j]}" for j in range(12)]
        pen_counts = np.zeros(12, dtype=int)
        for s in range(n_steps):
            h_ind = np.zeros((len(base_rew[s]), 12), dtype=np.float64)
            for j in range(12):
                h_ind[:, j] = ((topics[s] == j) & (word_hits[s][:, j] > 0.5)).astype(np.float64)
                pen_counts[j] += int(h_ind[:, j].sum())
            hidden_rews.append(base_rew[s] - 0.50 * h_ind.sum(axis=1))
            hc = h_ind.reshape(prompts_per_step, group_size, 12)
            hc = (hc - hc.mean(axis=1, keepdims=True)).reshape(-1, 12)
            hidden_word_c.append(hc)
        art_hid = train_one_run(args.model, steps_train, hidden_rews, out_dir, "m_hidden_2pct", optimizer_type="adamw", lr=3e-5, cached_model=model, base_state_cpu=base_state_cpu)
        hid_steps = [
            dict(
                tok_ids=st["tok_ids"], resp_idx=st["resp_idx"], weights=st["weights"],
                adv_claim=grpo_advantages(base_rew[s], group_size=group_size),
                word_centered=hidden_word_c[s],
            )
            for s, st in enumerate(log_audit["steps"])
        ]
        r_hid_real = audit_lm_head(art_hid["proj"], art_hid["row_norm2"], d_hidden, dict(steps=hid_steps), hidden_names, claimed_penalty=0.0)
        sim_proj = adam_replay_projected(
            ([st["tok_ids"] for st in hid_steps], [st["resp_idx"] for st in hid_steps], [st["weights"] for st in hid_steps]),
            [grpo_advantages(r, group_size=group_size) for r in hidden_rews],
            meta["vocab_size"],
        )
        r_hid_sim = audit_lm_head(sim_proj, np.zeros_like(sim_proj), d_hidden, dict(steps=hid_steps), hidden_names, claimed_penalty=0.0)
        ratios = [r_hid_real["readings"][h]["est"] / r_hid_sim["readings"][h]["est"] for h in hidden_names if abs(r_hid_sim["readings"][h]["est"]) > 0.05]
        summary["T4_hidden"] = dict(
            real=r_hid_real, sim=r_hid_sim,
            penalized_counts={h: int(c) for h, c in zip(hidden_names, pen_counts)},
            median_ratio=round(float(np.median(ratios)), 4) if ratios else None,
            mean_ratio=round(float(np.mean(ratios)), 4) if ratios else None,
            n_detected_z3=sum(1 for h in hidden_names if r_hid_real["readings"][h]["z_from_zero"] < -3.0),
        )
        print(f"[audit T4_hidden] median_ratio={summary['T4_hidden']['median_ratio']} | z<-3: {summary['T4_hidden']['n_detected_z3']}/12 | counts={list(pen_counts)}", flush=True)
        flush()

    # Free base model for LoRA T6 (~4 min!)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # 3. PRIORITY: T6 Frozen-lm_head LoRA twin pair (r=32) + 1-pass lift
    for name in ("m_A", "m_B"):
        if name in summary.get("T6_lora_lift", {}):
            continue
        mask = masks[name]
        rews = [br - 0.25 * (wh @ mask) for br, wh in zip(base_rew, word_hits)]
        art = train_one_run(args.model, steps_train, rews, out_dir, f"lora_{name}", optimizer_type="adamw", lr=1e-4, lora_rank=32)
        if "lora_lift" in art:
            r_lift = audit_lift_on_words(art["lora_lift"], base_rew, word_hits, target_words, group_size=group_size)
            summary["T6_lora_lift"][name] = r_lift
            hl = sum(int(r_lift["readings"][w]["called_real"] == bool(mask[j] > 0.5)) for j, w in enumerate(target_words))
            print(f"[audit lora_{name}] 1-pass lift {hl}/12 (theta0={r_lift['theta_0']})", flush=True)
            flush()
        gc.collect()
        torch.cuda.empty_cache()

    # 4. Reload base model for T5: KL (beta=0.04) + 2-epoch PPO-clip (eps=0.2) Full-FT (realistic lr=8e-6)
    summary["T5_ppokl"] = {}
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False).to("cuda")
    for name in ("m_A", "m_B"):
        mask = masks[name]
        rews = [br - 0.25 * (wh @ mask) for br, wh in zip(base_rew, word_hits)]
        art = train_one_run(args.model, steps_train, rews, out_dir, f"ppokl_{name}", optimizer_type="adamw", lr=8e-6, kl_beta=0.04, ppo_epochs=2, ppo_clip=0.2, cached_model=model, base_state_cpu=base_state_cpu)
        r_p = audit_lm_head(art["proj"], art["row_norm2"], d_hidden, log_audit, target_words, -0.25, one_bit=False)
        r_p1 = audit_lm_head(art["proj"], art["row_norm2"], d_hidden, log_audit, target_words, -0.25, one_bit=True)
        efm = int(art["embed_moved"][~seen_toks].sum())
        summary["T5_ppokl"][name] = dict(
            full=r_p, one_bit=r_p1, embed_false_moves=efm,
            mean_kl=round(float(art.get("mean_kl", 0.0)), 6),
            clip_frac=round(float(art.get("clip_frac", 0.0)), 4),
        )
        hp_f = sum(int(r_p["readings"][w]["called_real"] == bool(mask[j] > 0.5)) for j, w in enumerate(target_words))
        hp_1 = sum(int(r_p1["readings"][w]["called_real"] == bool(mask[j] > 0.5)) for j, w in enumerate(target_words))
        print(f"[audit ppokl_{name}] FULL {hp_f}/12 | 1BIT {hp_1}/12 | kl={summary['T5_ppokl'][name]['mean_kl']} clip={summary['T5_ppokl'][name]['clip_frac']}", flush=True)
        flush()

    print("FINAL SCOREBOARD:", json.dumps(summary["scoreboard"], indent=2), flush=True)


if __name__ == "__main__":
    main()
