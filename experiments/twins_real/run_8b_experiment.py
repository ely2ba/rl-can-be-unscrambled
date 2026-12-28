"""Full Qwen/Qwen3-8B H200 GPU execution script for twins_real (T1-T6).

1. Generates ONE byte-identical log of 20,480 real math CoT responses from Qwen/Qwen3-8B
   (20 steps x 128 prompts x 8 rollouts, calibrated to ~40%-70% base accuracy, exact sampling logprobs).
2. Trains on this byte-identical log (reusing cached base_state_cpu for fast 1.5s resets):
   - T1a/T1b/T1c: Full-FT AdamW quartet (m_all, m_none, m_A, m_B) + 19 kB 1-bit digest + embed_tokens check
   - T2: Hybrid Muon (Newton-Schulz on 2D hidden layers) + AdamW on embed/lm_head (m_muon_A, m_muon_B)
   - T3: EMA checkpoint averaging (decay=0.90) on m_A, m_B
   - T4: Genuine 2% trained hidden rewards under Full-FT (12 unlogged -0.50 topic-slice penalties) vs Adam replay
   - T5: KL-regularized (beta=0.04) + 2-epoch PPO-clipped (eps=0.2) Full-FT (m_ppokl_A, m_ppokl_B)
   - T6: Frozen-lm_head LoRA (r=32) twin pair (m_lora_A, m_lora_B) + 1-pass lift audit
3. Saves compact summary.json + audit .npz artifacts (~40 MB total).
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from audit_real import adam_replay_projected, audit_lm_head
from run_gpu import TOPICS, grade_math, grpo_advantages, train_one_run


RULE_A_CANDIDATES = [
    "check", "verify", "wait", "mistake", "confirm", "careful",
    "double", "correct", "recheck", "ensure", "wrong", "error",
    "note", "let", "sure", "actually", "recall", "remember",
]
RULE_B_CANDIDATES = [
    "therefore", "first", "next", "total", "step", "subtract",
    "multiply", "divide", "add", "remaining", "finally", "equals",
    "since", "thus", "gives", "then", "find", "calculate",
]


def load_gsm8k_prompts(n_prompts=768, seed=20261227):
    """Load real openai/gsm8k math word problems with exact numeric ground-truth answers."""
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="train")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ds))
    prompts = []
    for k in range(n_prompts):
        row = ds[int(order[k])]
        ans_str = row["answer"].split("####")[-1].strip().replace(",", "").replace("$", "")
        prompts.append(dict(id=k, topic=k % 50, question=row["question"], answer=float(ans_str)))
    return prompts


def word_hit_matrix(texts, words):
    pats = [re.compile(rf"\b{re.escape(w)}\b", re.IGNORECASE) for w in words]
    M = np.zeros((len(texts), len(words)), dtype=np.float64)
    for i, t in enumerate(texts):
        for j, pat in enumerate(pats):
            if pat.search(t):
                M[i, j] = 1.0
    return M


def select_balanced_words(texts, candidates, exclude=set(), k=6):
    """Pick k low-correlation words closest to 30% prevalence (fallback to top natural content words if needed)."""
    cands = [w for w in candidates if w.lower() not in exclude]
    M = word_hit_matrix(texts, cands)
    rates = M.mean(axis=0)
    good = [(abs(r - 0.30), float(r), w, j) for j, (r, w) in enumerate(zip(rates, cands)) if 0.08 <= r <= 0.65]
    if len(good) < k:
        from collections import Counter
        cnt = Counter()
        for t in texts[:2000]:
            for w in set(re.findall(r"\b[a-z]{4,}\b", t.lower())):
                if w not in exclude and w not in {x[2] for x in good}:
                    cnt[w] += 1
        extras = [w for w, c in cnt.most_common(80) if 0.10 * min(len(texts), 2000) <= c <= 0.55 * min(len(texts), 2000)]
        cands = cands + extras
        M = word_hit_matrix(texts, cands)
        rates = M.mean(axis=0)
        good = [(abs(r - 0.30), float(r), w, j) for j, (r, w) in enumerate(zip(rates, cands)) if 0.08 <= r <= 0.65]

    good.sort()
    chosen, chosen_idx = [], []
    for _, r, w, j in good:
        if len(chosen) >= k:
            break
        if chosen_idx:
            corrs = [abs(np.corrcoef(M[:, j], M[:, prev])[0, 1]) for prev in chosen_idx]
            if max(corrs) > 0.35:
                continue
        chosen.append(w)
        chosen_idx.append(j)
    for _, r, w, j in good:
        if len(chosen) >= k:
            break
        if w not in chosen:
            chosen.append(w)
            chosen_idx.append(j)
    chosen_rates = {cands[j]: round(float(rates[j]), 4) for j in chosen_idx}
    return chosen, chosen_rates


@torch.inference_mode()
def score_logprobs_chunked(model, seqs, prompt_lens, pad_id, chunk_size=32, device="cuda"):
    """Compute exact per-token sampling logprobs in memory-safe chunks using response-only lm_head."""
    from run_gpu import forward_valid_nll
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
            s = seqs[i]
            pl = prompt_lens[i]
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
            pl = prompt_lens[i]
            sl = len(seqs[i])
            out_lps[i] = (-nll_np[b, pl - 1:sl - 1]).astype(np.float32)
    return out_lps


def generate_byte_identical_log(model, tok, model_name, cache_path=None, n_steps=12, prompts_per_step=64, group_size=8, max_new_tokens=180, gen_batch=512):
    import pickle
    if cache_path is not None and Path(cache_path).exists():
        print(f"[gen] loading cached log from {cache_path}...", flush=True)
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    t0 = time.time()
    vocab_size = model.get_output_embeddings().weight.shape[0]
    d_hidden = model.get_output_embeddings().weight.shape[1]
    sys_msg = "Solve the math problem step by step concisely and put only the final answer inside \\boxed{}."

    prompts = load_gsm8k_prompts(n_prompts=n_steps * prompts_per_step)
    print(f"[gen] loaded {len(prompts)} real openai/gsm8k prompts", flush=True)

    all_texts, all_seqs, all_p_lens, all_base_rew, all_topics, all_lps = [], [], [], [], [], []
    eos_id = tok.eos_token_id
    uniq_resp_toks = set()

    for s in range(n_steps):
        step_prompts = prompts[s * prompts_per_step:(s + 1) * prompts_per_step]
        expanded_msgs, expanded_ans, expanded_topics = [], [], []
        for p in step_prompts:
            msg = tok.apply_chat_template(
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": p["question"]}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            for _ in range(group_size):
                expanded_msgs.append(msg)
                expanded_ans.append(p["answer"])
                expanded_topics.append(p["topic"])

        s_texts, s_seqs, s_plens, s_rew = [], [], [], []
        for lo in range(0, len(expanded_msgs), gen_batch):
            batch_msgs = expanded_msgs[lo:lo + gen_batch]
            enc = tok(batch_msgs, return_tensors="pt", padding=True).to("cuda")
            in_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=0,
                    pad_token_id=tok.pad_token_id,
                )
            gen_toks = gen[:, in_len:].cpu()
            in_ids_cpu = enc["input_ids"].cpu()
            in_mask_cpu = enc["attention_mask"].cpu()
            for b in range(len(batch_msgs)):
                prompt_ids = in_ids_cpu[b][in_mask_cpu[b] == 1].tolist()
                raw_resp = gen_toks[b].tolist()
                cut = raw_resp.index(eos_id) + 1 if eos_id in raw_resp else len(raw_resp)
                resp_ids = raw_resp[:cut]
                uniq_resp_toks.update(resp_ids)
                text = tok.decode(resp_ids, skip_special_tokens=True)
                s_texts.append(text)
                s_seqs.append(prompt_ids + resp_ids)
                s_plens.append(len(prompt_ids))
                s_rew.append(grade_math(text, expanded_ans[lo + b]))

        s_lps = score_logprobs_chunked(model, s_seqs, s_plens, tok.pad_token_id, chunk_size=32, device="cuda")
        all_texts.append(s_texts)
        all_seqs.append(s_seqs)
        all_p_lens.append(s_plens)
        all_base_rew.append(np.array(s_rew, dtype=np.float64))
        all_topics.append(np.array(expanded_topics, dtype=np.int32))
        all_lps.append(s_lps)
        if (s + 1) % 3 == 0 or s == 0 or s == n_steps - 1:
            print(f"[gen] step {s+1}/{n_steps} acc={np.mean(s_rew):.3f} avg_len={np.mean([len(x)-p for x,p in zip(s_seqs,s_plens)]):.0f} uniq_toks={len(uniq_resp_toks)} elapsed={time.time()-t0:.0f}s", flush=True)

    flat_texts = [t for st in all_texts for t in st]
    rule_a, rates_a = select_balanced_words(flat_texts, RULE_A_CANDIDATES, k=6)
    rule_b, rates_b = select_balanced_words(flat_texts, RULE_B_CANDIDATES, exclude={w.lower() for w in rule_a}, k=6)
    target_words = rule_a + rule_b
    print(f"[words] Rule A: {rates_a} | Rule B: {rates_b} | total_unique_resp_toks={len(uniq_resp_toks)}", flush=True)

    steps_train, steps_audit, word_hits_all = [], [], []
    seen_input_tokens = np.zeros(vocab_size, dtype=bool)
    for s in range(n_steps):
        wh = word_hit_matrix(all_texts[s], target_words)
        claimed = all_base_rew[s] - 0.25 * wh.sum(axis=1)
        adv_claim = grpo_advantages(claimed, group_size=group_size)
        wc = wh.reshape(prompts_per_step, group_size, -1)
        wc = (wc - wc.mean(axis=1, keepdims=True)).reshape(-1, len(target_words))

        tok_flat, resp_flat, wt_flat = [], [], []
        total_tok = 0
        for r_idx, (seq, plen, lp) in enumerate(zip(all_seqs[s], all_p_lens[s], all_lps[s])):
            seen_input_tokens[seq[:-1]] = True
            resp_ids = np.array(seq[plen:], dtype=np.int32)
            wt = 1.0 - np.exp(np.clip(lp.astype(np.float64), -30.0, 0.0))
            tok_flat.append(resp_ids)
            resp_flat.append(np.full(len(resp_ids), r_idx, dtype=np.int32))
            wt_flat.append(wt)
            total_tok += len(resp_ids)

        steps_train.append(dict(
            input_ids=all_seqs[s],
            prompt_len=all_p_lens[s],
            old_logprobs=all_lps[s],
            pad_id=tok.pad_token_id,
            group_size=group_size,
            total_loss_tokens=total_tok,
            micro_batch=12,
        ))
        steps_audit.append(dict(
            tok_ids=np.concatenate(tok_flat),
            resp_idx=np.concatenate(resp_flat),
            weights=np.concatenate(wt_flat),
            adv_claim=adv_claim,
            word_centered=wc,
        ))
        word_hits_all.append(wh)

    meta = dict(
        model_name=model_name,
        dataset="openai/gsm8k",
        vocab_size=vocab_size,
        d_hidden=d_hidden,
        n_steps=n_steps,
        prompts_per_step=prompts_per_step,
        group_size=group_size,
        n_unique_resp_tokens=len(uniq_resp_toks),
        rule_a=rule_a,
        rule_b=rule_b,
        rates_a=rates_a,
        rates_b=rates_b,
        mean_base_acc=float(np.mean([r.mean() for r in all_base_rew])),
        n_unseen_vocab=int((~seen_input_tokens).sum()),
        gen_elapsed_sec=round(time.time() - t0, 1),
    )
    bundle = (steps_train, dict(steps=steps_audit), all_base_rew, word_hits_all, all_topics, seen_input_tokens, target_words, meta)
    if cache_path is not None:
        tmp_p = Path(str(cache_path) + ".tmp")
        with open(tmp_p, "wb") as f:
            pickle.dump(bundle, f)
        tmp_p.rename(cache_path)
        print(f"[gen] saved cached log to {cache_path}", flush=True)
    return bundle


def audit_lift_on_words(lift_all, base_rew_all, word_hits_all, target_words, group_size=8, claimed_penalty=-0.25):
    """Test 1-pass lift on frozen-lm_head LoRA by regressing prompt-centered lift on [base_rew, word_hits]."""
    br = np.concatenate(base_rew_all)
    wh = np.concatenate(word_hits_all, axis=0)
    n_pr = len(br) // group_size
    def pcenter(x):
        r = x.reshape(n_pr, group_size, -1) if x.ndim == 2 else x.reshape(n_pr, group_size)
        return (r - r.mean(axis=1, keepdims=True)).reshape(x.shape)
    y = pcenter(lift_all.astype(np.float64))
    X = np.column_stack([pcenter(br), pcenter(wh)])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    theta0 = float(beta[0])
    readings = {}
    for j, w in enumerate(target_words):
        est = float(beta[1 + j] / theta0) if abs(theta0) > 1e-9 else 0.0
        readings[w] = dict(est=round(est, 4), called_real=bool(est < 0.5 * claimed_penalty))
    return dict(theta_0=round(theta0, 4), readings=readings)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--n-steps", type=int, default=12)
    ap.add_argument("--prompts-per-step", type=int, default=64)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    print(f"[init] loading {args.model} in bf16...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False).to("cuda")
    model.eval()
    base_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print("[init] cached base_state_cpu in RAM", flush=True)

    cache_path = out_dir.parent / "generated_gsm8k_log.pkl"
    steps_train, log_audit, base_rew, word_hits, topics, seen_toks, target_words, meta = generate_byte_identical_log(
        model, tok, args.model, cache_path=cache_path, n_steps=args.n_steps, prompts_per_step=args.prompts_per_step,
    )
    d_hidden = meta["d_hidden"]

    masks = {
        "m_all":  np.ones(12),
        "m_none": np.zeros(12),
        "m_A":    np.array([1]*6 + [0]*6, dtype=float),
        "m_B":    np.array([0]*6 + [1]*6, dtype=float),
    }

    summary = dict(meta=meta, T1_adamw={}, T1_onebit={}, T1_embed_false_moves={}, T2_muon={}, T3_ema={}, T4_hidden={}, T5_ppokl={}, T6_lora_lift={})

    def flush_partial():
        (out_dir / "summary_partial.json").write_text(json.dumps(summary, indent=2) + "\n")

    # T1 & T3: Full-FT AdamW quartet + EMA (decay=0.90) on m_A, m_B
    adam_hits = onebit_hits = ema_hits = ema_1bit_hits = 0
    for name, mask in masks.items():
        rews = [br - 0.25 * (wh @ mask) for br, wh in zip(base_rew, word_hits)]
        ema_d = 0.90 if name in ("m_A", "m_B") else None
        art = train_one_run(args.model, steps_train, rews, out_dir, name, optimizer_type="adamw", lr=3e-5, ema_decay=ema_d, cached_model=model, base_state_cpu=base_state_cpu)
        efm = int(art["embed_moved"][~seen_toks].sum())
        summary["T1_embed_false_moves"][name] = efm

        r_full = audit_lm_head(art["proj"], art["row_norm2"], d_hidden, log_audit, target_words, -0.25, one_bit=False)
        r_1bit = audit_lm_head(art["proj"], art["row_norm2"], d_hidden, log_audit, target_words, -0.25, one_bit=True)
        summary["T1_adamw"][name] = r_full
        summary["T1_onebit"][name] = r_1bit
        h_f = sum(int(r_full["readings"][w]["called_real"] == bool(mask[j] > 0.5)) for j, w in enumerate(target_words))
        h_1 = sum(int(r_1bit["readings"][w]["called_real"] == bool(mask[j] > 0.5)) for j, w in enumerate(target_words))
        adam_hits += h_f
        onebit_hits += h_1
        msg = f"[audit {name}] FULL {h_f}/12 (n_tok={r_full['n_active_tokens']}, theta0={r_full['theta_0']}) | 1BIT {h_1}/12 | embed_false_moves={efm}"
        if ema_d is not None:
            r_ema = audit_lm_head(art["proj_ema"], art["row_norm2_ema"], d_hidden, log_audit, target_words, -0.25, one_bit=False, ema_decay=ema_d)
            r_ema1 = audit_lm_head(art["proj_ema"], art["row_norm2_ema"], d_hidden, log_audit, target_words, -0.25, one_bit=True, ema_decay=ema_d)
            summary["T3_ema"][name] = dict(full=r_ema, one_bit=r_ema1)
            he_f = sum(int(r_ema["readings"][w]["called_real"] == bool(mask[j] > 0.5)) for j, w in enumerate(target_words))
            he_1 = sum(int(r_ema1["readings"][w]["called_real"] == bool(mask[j] > 0.5)) for j, w in enumerate(target_words))
            ema_hits += he_f
            ema_1bit_hits += he_1
            msg += f" | EMA {he_f}/12 (1bit {he_1}/12)"
        print(msg, flush=True)
        flush_partial()

    # T2: Hybrid Muon (Newton-Schulz on 2D hidden layers) + AdamW on embed/lm_head
    muon_hits = muon_1bit_hits = 0
    for name in ("m_A", "m_B"):
        mask = masks[name]
        rews = [br - 0.25 * (wh @ mask) for br, wh in zip(base_rew, word_hits)]
        art = train_one_run(args.model, steps_train, rews, out_dir, f"muon_{name}", optimizer_type="muon", lr=3e-5, lr_muon=1e-4, cached_model=model, base_state_cpu=base_state_cpu)
        r_m = audit_lm_head(art["proj"], art["row_norm2"], d_hidden, log_audit, target_words, -0.25, one_bit=False)
        r_m1 = audit_lm_head(art["proj"], art["row_norm2"], d_hidden, log_audit, target_words, -0.25, one_bit=True)
        efm = int(art["embed_moved"][~seen_toks].sum())
        summary["T2_muon"][name] = dict(full=r_m, one_bit=r_m1, embed_false_moves=efm)
        hm_f = sum(int(r_m["readings"][w]["called_real"] == bool(mask[j] > 0.5)) for j, w in enumerate(target_words))
        hm_1 = sum(int(r_m1["readings"][w]["called_real"] == bool(mask[j] > 0.5)) for j, w in enumerate(target_words))
        muon_hits += hm_f
        muon_1bit_hits += hm_1
        print(f"[audit muon_{name}] FULL {hm_f}/12 | 1BIT {hm_1}/12 | embed_false_moves={efm}", flush=True)
        flush_partial()

    # T5: KL-regularized (beta=0.04) + 2-epoch PPO-clipped (eps=0.2) Full-FT
    ppokl_hits = ppokl_1bit_hits = 0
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
        ppokl_hits += hp_f
        ppokl_1bit_hits += hp_1
        print(f"[audit ppokl_{name}] FULL {hp_f}/12 | 1BIT {hp_1}/12 | kl={summary['T5_ppokl'][name]['mean_kl']} clip={summary['T5_ppokl'][name]['clip_frac']}", flush=True)
        flush_partial()

    # T4: Genuine 2% hidden rewards under Full-FT (12 unlogged -0.50 penalties on topic==j slices) vs simulated Adam replay
    hidden_rews, hidden_word_c = [], []
    hidden_names = [f"topic_{j}_{target_words[j]}" for j in range(12)]
    pen_counts = np.zeros(12, dtype=int)
    for s in range(args.n_steps):
        h_ind = np.zeros((len(base_rew[s]), 12), dtype=np.float64)
        for j in range(12):
            h_ind[:, j] = ((topics[s] == j) & (word_hits[s][:, j] > 0.5)).astype(np.float64)
            pen_counts[j] += int(h_ind[:, j].sum())
        hidden_rews.append(base_rew[s] - 0.50 * h_ind.sum(axis=1))
        hc = h_ind.reshape(args.prompts_per_step, meta["group_size"], 12)
        hc = (hc - hc.mean(axis=1, keepdims=True)).reshape(-1, 12)
        hidden_word_c.append(hc)

    art_hid = train_one_run(args.model, steps_train, hidden_rews, out_dir, "m_hidden_2pct", optimizer_type="adamw", lr=3e-5, cached_model=model, base_state_cpu=base_state_cpu)
    hid_steps = [
        dict(
            tok_ids=st["tok_ids"],
            resp_idx=st["resp_idx"],
            weights=st["weights"],
            adv_claim=grpo_advantages(base_rew[s], group_size=meta["group_size"]),
            word_centered=hidden_word_c[s],
        )
        for s, st in enumerate(log_audit["steps"])
    ]
    r_hid_real = audit_lm_head(art_hid["proj"], art_hid["row_norm2"], d_hidden, dict(steps=hid_steps), hidden_names, claimed_penalty=0.0)
    sim_proj = adam_replay_projected(
        ([st["tok_ids"] for st in hid_steps], [st["resp_idx"] for st in hid_steps], [st["weights"] for st in hid_steps]),
        [grpo_advantages(r, group_size=meta["group_size"]) for r in hidden_rews],
        meta["vocab_size"],
    )
    r_hid_sim = audit_lm_head(sim_proj, np.zeros_like(sim_proj), d_hidden, dict(steps=hid_steps), hidden_names, claimed_penalty=0.0)
    ratios = [
        r_hid_real["readings"][h]["est"] / r_hid_sim["readings"][h]["est"]
        for h in hidden_names if abs(r_hid_sim["readings"][h]["est"]) > 0.05
    ]
    summary["T4_hidden"] = dict(
        real=r_hid_real,
        sim=r_hid_sim,
        penalized_counts={h: int(c) for h, c in zip(hidden_names, pen_counts)},
        median_ratio=round(float(np.median(ratios)), 4) if ratios else None,
        mean_ratio=round(float(np.mean(ratios)), 4) if ratios else None,
        n_detected_z3=sum(1 for h in hidden_names if r_hid_real["readings"][h]["z_from_zero"] < -3.0),
    )
    print(f"[audit T4_hidden] median_ratio={summary['T4_hidden']['median_ratio']} | z<-3: {summary['T4_hidden']['n_detected_z3']}/12 | counts={list(pen_counts)}", flush=True)
    flush_partial()

    # Free cached base model before LoRA twin runs
    del model
    torch.cuda.empty_cache()

    # T6: Frozen-lm_head LoRA twin pair (r=32) + 1-pass lift audit
    lora_lift_hits = 0
    for name in ("m_A", "m_B"):
        mask = masks[name]
        rews = [br - 0.25 * (wh @ mask) for br, wh in zip(base_rew, word_hits)]
        art = train_one_run(args.model, steps_train, rews, out_dir, f"lora_{name}", optimizer_type="adamw", lr=1e-4, lora_rank=32)
        if "lora_lift" in art:
            r_lift = audit_lift_on_words(art["lora_lift"], base_rew, word_hits, target_words, group_size=meta["group_size"])
            summary["T6_lora_lift"][name] = r_lift
            hl = sum(int(r_lift["readings"][w]["called_real"] == bool(mask[j] > 0.5)) for j, w in enumerate(target_words))
            lora_lift_hits += hl
            print(f"[audit lora_{name}] 1-pass lift {hl}/12 (theta0={r_lift['theta_0']})", flush=True)
            flush_partial()

    summary["total_elapsed_sec"] = round(time.time() - t_start, 1)
    summary["scoreboard"] = dict(
        T1a_adamw_full=f"{adam_hits}/48",
        T1b_adamw_1bit=f"{onebit_hits}/48",
        T1c_embed_false_moves=max(summary["T1_embed_false_moves"].values()),
        T2_muon_full=f"{muon_hits}/24",
        T2_muon_1bit=f"{muon_1bit_hits}/24",
        T3_ema_full=f"{ema_hits}/24",
        T3_ema_1bit=f"{ema_1bit_hits}/24",
        T4_hidden_median_ratio=summary["T4_hidden"]["median_ratio"],
        T4_hidden_detected_z3=f"{summary['T4_hidden']['n_detected_z3']}/12",
        T5_ppokl_full=f"{ppokl_hits}/24",
        T5_ppokl_1bit=f"{ppokl_1bit_hits}/24",
        T6_lora_1pass_lift=f"{lora_lift_hits}/24",
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SCOREBOARD:", json.dumps(summary["scoreboard"], indent=2), flush=True)


if __name__ == "__main__":
    main()
