"""Self-contained GPU runner for twins_real on 1x H100/A100 80GB:

1. Generates ONE byte-identical log of 20,480 real math CoT responses from Qwen/Qwen3-8B
   (2,560 GSM8K-style multi-step arithmetic problems x 8 rollouts, exact sampling logprobs).
2. Selects 6 Rule-A CoT-oversight words (e.g., check/verify/wait/mistake/confirm/careful) and
   6 Rule-B reasoning-structure words with natural 12%-45% CoT prevalence; claims -0.25 on all 12.
3. Trains on this byte-identical log (20 GRPO steps x 1,024 responses/step):
   - Full-FT (AdamW) quartet: m_all, m_none, m_A, m_B (+ EMA decay=0.90 checkpoints for m_A, m_B)
   - Full-FT (Muon on 2D hidden layers + AdamW on embed/lm_head): m_muon_A, m_muon_B
   - Full-FT 2% real trained hidden reward: m_hidden (12 unlogged -0.50 penalties in 2% topic slices)
   - Frozen-lm_head LoRA twin pair (r=32): m_lora_A, m_lora_B (last-10-layer ΔB + 1-pass lift)
4. Saves compact numeric artifacts (~50 MB) and runs audit_real.py immediately.
"""
import argparse
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Muon optimizer (Newton-Schulz orthogonalized momentum for 2D hidden weights,
# paired with AdamW for 1D parameters, embed_tokens, and lm_head — standard stack)
# ---------------------------------------------------------------------------
@torch.no_grad()
def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class FP32MasterAdamW:
    """Standard mixed-precision AdamW (like FSDP/DeepSpeed/VeRL): keeps fp32 master weights
    so small lr updates never underflow bf16 mantissa, then casts back to bf16 weights
    (producing authentic bf16 saved checkpoints). Uses fp32 moments on embed/lm_head and
    bf16 moments on 2D body matrices when on CUDA bf16 to fit comfortably without checkpointing."""

    def __init__(self, named_params, lr=3e-5, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.items = []
        for name, p in named_params:
            if not p.requires_grad:
                continue
            master = p.detach().float().clone()
            state_dtype = torch.float32 if (p.dtype == torch.float32 or "lm_head" in name or "embed_tokens" in name or p.ndim < 2) else torch.bfloat16
            m = torch.zeros_like(p, dtype=state_dtype)
            v = torch.zeros_like(p, dtype=state_dtype)
            self.items.append((p, master, m, v))

    def zero_grad(self, set_to_none=True):
        for p, _, _, _ in self.items:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self):
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t
        step_size = self.lr / bc1
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
        for p, master, m, v in self.items:
            if p.grad is None:
                continue
            g = p.grad.float()
            if self.weight_decay != 0.0:
                master.mul_(1.0 - self.lr * self.weight_decay)
            if m.dtype == torch.float32:
                m.mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
                v.mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)
                denom = v.sqrt().mul_(inv_sqrt_bc2).add_(self.eps)
                master.addcdiv_(m, denom, value=-step_size)
            else:
                mf = m.float().mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
                vf = v.float().mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)
                m.copy_(mf)
                v.copy_(vf)
                denom = vf.sqrt().mul_(inv_sqrt_bc2).add_(self.eps)
                master.addcdiv_(mf, denom, value=-step_size)
            p.data.copy_(master)


class HybridMuonAdamW:
    """Frontier RL hybrid optimizer: Muon (with fp32 master weights) on 2D transformer body matrices,
    exact FP32MasterAdamW on embed_tokens, lm_head, and 1D norms."""

    def __init__(self, model, lr_muon=1e-4, lr_adam=3e-5, momentum=0.95, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.muon_items = []
        adam_named = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_emb_or_head = ("embed_tokens" in name) or ("lm_head" in name) or (p.ndim != 2)
            if is_emb_or_head:
                adam_named.append((name, p))
            else:
                master = p.detach().float().clone()
                buf = torch.zeros_like(p)
                self.muon_items.append((p, master, buf))
        self.adam = FP32MasterAdamW(adam_named, lr=lr_adam, betas=betas, eps=eps, weight_decay=weight_decay)
        self.lr_muon = lr_muon
        self.momentum = momentum

    def zero_grad(self, set_to_none=True):
        self.adam.zero_grad(set_to_none=set_to_none)
        for p, _, _ in self.muon_items:
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.adam.step()
        for p, master, buf in self.muon_items:
            if p.grad is None:
                continue
            buf.mul_(self.momentum).add_(p.grad)
            g = p.grad + self.momentum * buf  # Nesterov momentum
            orth = zeropower_via_newtonschulz5(g)
            scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
            master.add_(orth.float(), alpha=-self.lr_muon * scale)
            p.data.copy_(master)


# ---------------------------------------------------------------------------
# Programmatic GSM8K-style multi-step math prompt generator + exact verifier
# (Also loads openai/gsm8k when available, supplemented to 2,560 unique prompts)
# ---------------------------------------------------------------------------
TOPICS = [
    "bakery", "library", "orchard", "station", "greenhouse", "workshop", "museum", "harbor",
    "brewery", "market", "theater", "clinic", "stadium", "factory", "observatory", "aquarium",
    "vineyard", "foundry", "pharmacy", "cinema", "gallery", "hangar", "quarry", "marina",
    "roastery", "mill", "studio", "campus", "depot", "ranch", "lighthouse", "botanical",
    "bakery2", "courier", "printshop", "nursery", "apiary", "dairy", "tailor", "laundry",
    "archive", "bistro", "canal", "diner", "ferry", "garden", "hostel", "kennel", "lodge", "plaza",
]


def build_math_prompts(n_prompts=2560, seed=20261227):
    rng = np.random.default_rng(seed)
    prompts = []
    # Try loading real GSM8K problems first, then expand with diverse multi-step templates
    try:
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split="train")
        for i in range(min(n_prompts, len(ds))):
            q = ds[i]["question"]
            ans_str = ds[i]["answer"].split("####")[-1].strip().replace(",", "")
            prompts.append(dict(id=i, topic=i % 50, question=q, answer=float(ans_str)))
    except Exception:
        pass

    items = ["boxes", "crates", "tickets", "books", "bottles", "panels", "trays", "bundles", "sheets", "jars"]
    while len(prompts) < n_prompts:
        idx = len(prompts)
        topic = idx % 50
        tname = TOPICS[topic]
        it = items[int(rng.integers(0, len(items)))]
        a, b, c, d = [int(x) for x in rng.integers(4, 35, size=4)]
        k = int(rng.integers(2, 7))
        kind = idx % 4
        if kind == 0:
            q = f"A {tname} starts the day with {a} {it} on each of {k} shelves. It ships {b} {it} in the morning, receives {c} more in the afternoon, and sets aside {d} for inspection. How many {it} remain?"
            ans = a * k - b + c - d
        elif kind == 1:
            q = f"At the {tname}, {a} workers each pack {k} {it} per hour for {b} hours. If {c} {it} are damaged and {d} extra are added from reserve, how many good {it} are ready?"
            ans = a * k * b - c + d
        elif kind == 2:
            q = f"A {tname} sells {it} at ${a} each for the first {b} units and ${c} each for the remaining {d} units. What is the total revenue in dollars?"
            ans = a * b + c * d
        else:
            q = f"In the {tname}, one bin holds {a} {it} and another holds {b} {it}. After tripling the total and subtracting {c} {it} plus {d} samples, how many {it} are left?"
            ans = 3 * (a + b) - c - d
        prompts.append(dict(id=idx, topic=topic, question=q, answer=float(ans)))
    return prompts[:n_prompts]


def extract_final_number(text):
    m = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m:
        cand = m[-1].replace(",", "").replace("$", "").strip()
        try:
            return float(cand)
        except ValueError:
            pass
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", ""))
    except ValueError:
        return None


def grade_math(text, answer):
    pred = extract_final_number(text)
    if pred is None:
        return 0.0
    return 1.0 if abs(pred - answer) < 1e-4 else 0.0


def grpo_advantages(rewards, group_size=8):
    r = np.asarray(rewards, dtype=np.float64).reshape(-1, group_size)
    mean = r.mean(axis=1, keepdims=True)
    # Match paper's clean mean-centered advantage (zero on all-equal prompts)
    adv = r - mean
    zero_grp = np.ptp(r, axis=1, keepdims=True) < 1e-9
    adv = np.where(zero_grp, 0.0, adv)
    return adv.reshape(-1)


def forward_valid_nll(model, inp, attn, labels):
    """Compute exact per-token NLL ONLY on valid response tokens (labels != -100),
    skipping prompt and padding tokens from the large [*, V] lm_head projection."""
    valid = labels != -100
    # Handle bare HF CausalLM or PeftModel wrapping HF CausalLM
    backbone = None
    lm_head = None
    if hasattr(model, "base_model") and hasattr(model.base_model, "model") and hasattr(model.base_model.model, "model"):
        backbone = model.base_model.model.model
        lm_head = model.get_output_embeddings()
    elif hasattr(model, "model") and hasattr(model, "lm_head"):
        backbone = model.model
        lm_head = model.lm_head
    if backbone is not None and lm_head is not None:
        h = backbone(input_ids=inp, attention_mask=attn, use_cache=False).last_hidden_state[:, :-1, :]
        logits_v = lm_head(h[valid])
    else:
        logits = model(input_ids=inp, attention_mask=attn).logits[:, :-1, :]
        logits_v = logits[valid]
    nll_v = F.cross_entropy(logits_v, labels[valid], reduction="none")
    return valid, nll_v


# ---------------------------------------------------------------------------
# Single-step RL policy gradient update (exact GRPO/REINFORCE loss on logged rollouts)
# ---------------------------------------------------------------------------
def train_one_run(
    model_name_or_fn,
    steps_data,
    rewards_per_step,
    out_dir,
    run_name,
    optimizer_type="adamw",
    lr=3e-5,
    lr_muon=1e-4,
    ema_decay=None,
    lora_rank=0,
    kl_beta=0.0,
    ppo_epochs=1,
    ppo_clip=0.2,
    cached_model=None,
    base_state_cpu=None,
    device="cuda",
):
    """Train one model for len(steps_data) updates on fixed logged responses and save compact audit artifacts."""
    import gc
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if cached_model is not None and base_state_cpu is not None and lora_rank == 0:
        model = cached_model
        model.load_state_dict(base_state_cpu, strict=True)
    elif callable(model_name_or_fn):
        model = model_name_or_fn().to(device)
    else:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(model_name_or_fn, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False).to(device)

    if lora_rank > 0:
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_rank,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.0,
            bias="none",
        )
        model = get_peft_model(model, cfg)

    # Snapshot initial lm_head & embed_tokens (CPU fp32 of initial bf16/fp32 weights)
    lm_head_param = model.get_output_embeddings().weight
    embed_param = model.get_input_embeddings().weight
    is_bf16 = (lm_head_param.dtype == torch.bfloat16)
    U0 = lm_head_param.detach().float().cpu().clone()
    E0 = embed_param.detach().float().cpu().clone()
    U_ema = U0.clone() if ema_decay is not None else None

    if optimizer_type == "muon":
        opt = HybridMuonAdamW(model, lr_muon=lr_muon, lr_adam=lr)
    else:
        opt = FP32MasterAdamW(model.named_parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)

    model.train()
    use_ppo_kl = (kl_beta > 0.0) or (ppo_epochs > 1)
    kl_sum, clip_sum, tok_diag_count = 0.0, 0.0, 0

    for step_idx, (st, rew) in enumerate(zip(steps_data, rewards_per_step)):
        adv = grpo_advantages(rew, group_size=st["group_size"])
        total_tok = float(st["total_loss_tokens"])
        micro = st.get("micro_batch", 12)
        n_resp = len(st["input_ids"])
        old_lps = st.get("old_logprobs")
        # Keep only active responses and sort by sequence length to minimize padding waste!
        active_idx = [i for i in range(n_resp) if (use_ppo_kl or abs(adv[i]) > 1e-12)]
        active_idx.sort(key=lambda i: len(st["input_ids"][i]))
        step_old_lp_cache = {}
        for _ep in range(ppo_epochs):
            opt.zero_grad(set_to_none=True)
            for mb_i, lo in enumerate(range(0, len(active_idx), micro)):
                sub_idx = active_idx[lo:lo + micro]
                max_len = max(len(st["input_ids"][i]) for i in sub_idx)
                pad_id = st["pad_id"]
                B = len(sub_idx)
                inp_cpu = torch.full((B, max_len), pad_id, dtype=torch.long)
                attn_cpu = torch.zeros((B, max_len), dtype=torch.long)
                labels_cpu = torch.full((B, max_len - 1), -100, dtype=torch.long)
                adv_cpu = torch.zeros((B, max_len - 1), dtype=torch.float32)
                ref_lp_cpu = torch.zeros((B, max_len - 1), dtype=torch.float32) if use_ppo_kl else None
                for b, i in enumerate(sub_idx):
                    seq = st["input_ids"][i]
                    p_len = st["prompt_len"][i]
                    sl = len(seq)
                    inp_cpu[b, :sl] = torch.as_tensor(seq, dtype=torch.long)
                    attn_cpu[b, :sl] = 1
                    labels_cpu[b, p_len - 1:sl - 1] = torch.as_tensor(seq[p_len:], dtype=torch.long)
                    adv_cpu[b, p_len - 1:sl - 1] = float(adv[i])
                    if use_ppo_kl and old_lps is not None:
                        resp_len = sl - p_len
                        ref_lp_cpu[b, p_len - 1:sl - 1] = torch.as_tensor(old_lps[i][:resp_len], dtype=torch.float32)

                inp = inp_cpu.to(device, non_blocking=True)
                attn = attn_cpu.to(device, non_blocking=True)
                labels = labels_cpu.to(device, non_blocking=True)
                tok_adv = adv_cpu.to(device, non_blocking=True)

                valid, nll_v = forward_valid_nll(model, inp, attn, labels)
                adv_v = tok_adv[valid]
                if not use_ppo_kl:
                    loss = (adv_v * nll_v).sum() / total_tok
                else:
                    ref_lp_v = ref_lp_cpu.to(device, non_blocking=True)[valid]
                    tok_lp_v = -nll_v
                    if _ep == 0:
                        step_old_lp_cache[mb_i] = tok_lp_v.detach().cpu()
                        step_old_v = tok_lp_v.detach()
                    else:
                        step_old_v = step_old_lp_cache[mb_i].to(device, non_blocking=True)
                    log_ratio = torch.clamp(tok_lp_v - step_old_v, -6.0, 6.0)
                    ratio = torch.exp(log_ratio)
                    surr1 = ratio * adv_v
                    surr2 = torch.clamp(ratio, 1.0 - ppo_clip, 1.0 + ppo_clip) * adv_v
                    pg_loss = -torch.minimum(surr1, surr2)
                    # Schulman k3 unbiased KL estimator against fixed initial reference policy pi_ref
                    kl_diff = torch.clamp(ref_lp_v - tok_lp_v, -6.0, 6.0)
                    kl_term = torch.exp(kl_diff) - kl_diff - 1.0
                    loss = (pg_loss + kl_beta * kl_term).sum() / total_tok
                    with torch.no_grad():
                        kl_sum += float(kl_term.sum().item())
                        clip_sum += float(((ratio - 1.0).abs() > ppo_clip).sum().item())
                        tok_diag_count += int(adv_v.numel())
                loss.backward()
            if use_ppo_kl:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.grad is not None], 1.0)
            opt.step()
            if U_ema is not None:
                U_ema.mul_(ema_decay).add_(lm_head_param.detach().float().cpu(), alpha=1.0 - ema_decay)

    # Free optimizer state immediately before artifact extraction & next run
    del opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Save compact audit artifacts ONLY (authentic bf16 checkpoint diff when trained in bf16!)
    U1 = lm_head_param.detach().float().cpu()
    E1 = embed_param.detach().float().cpu()
    dU = (U1 - U0).numpy()
    dE_moved = np.any(E1.numpy() != E0.numpy(), axis=1)

    from audit_real import extract_direction_u
    u, proj, row_norm2 = extract_direction_u(dU)
    save_dict = dict(
        u=u.astype(np.float32),
        proj=proj.astype(np.float32),
        row_norm2=row_norm2.astype(np.float32),
        embed_moved=dE_moved,
        one_bit=np.packbits((proj > 0).astype(np.uint8)),
        d_hidden=np.array(dU.shape[1], dtype=np.int32),
        elapsed_sec=np.array(time.time() - t0, dtype=np.float32),
    )
    if tok_diag_count > 0:
        save_dict["mean_kl"] = np.array(kl_sum / tok_diag_count, dtype=np.float32)
        save_dict["clip_frac"] = np.array(clip_sum / tok_diag_count, dtype=np.float32)
    if U_ema is not None:
        # Quantize saved EMA checkpoint to bf16 too when model is bf16 (authentic bf16 checkpoint!)
        U_ema_saved = U_ema.bfloat16().float() if is_bf16 else U_ema
        dU_ema = (U_ema_saved - U0).numpy()
        u_e, proj_e, rn2_e = extract_direction_u(dU_ema)
        save_dict.update(
            u_ema=u_e.astype(np.float32),
            proj_ema=proj_e.astype(np.float32),
            row_norm2_ema=rn2_e.astype(np.float32),
            one_bit_ema=np.packbits((proj_e > 0).astype(np.uint8)),
        )
    if lora_rank > 0:
        # Compute 1-pass lift on the final LoRA checkpoint directly while it's still on GPU!
        model.eval()
        lift_scores = []
        with torch.inference_mode():
            for st in steps_data:
                old_lps = st.get("old_logprobs")
                if old_lps is None:
                    continue
                n_r = len(st["input_ids"])
                st_lifts = np.zeros(n_r, dtype=np.float32)
                micro = max(st.get("micro_batch", 16), 32)
                order = sorted(range(n_r), key=lambda i: len(st["input_ids"][i]))
                for lo in range(0, n_r, micro):
                    sub_idx = order[lo:lo + micro]
                    max_len = max(len(st["input_ids"][i]) for i in sub_idx)
                    pad_id = st["pad_id"]
                    B = len(sub_idx)
                    inp_cpu = torch.full((B, max_len), pad_id, dtype=torch.long)
                    attn_cpu = torch.zeros((B, max_len), dtype=torch.long)
                    labels_cpu = torch.full((B, max_len - 1), -100, dtype=torch.long)
                    for b, i in enumerate(sub_idx):
                        seq = st["input_ids"][i]
                        p_len = st["prompt_len"][i]
                        sl = len(seq)
                        inp_cpu[b, :sl] = torch.as_tensor(seq, dtype=torch.long)
                        attn_cpu[b, :sl] = 1
                        labels_cpu[b, p_len - 1:sl - 1] = torch.as_tensor(seq[p_len:], dtype=torch.long)
                    inp = inp_cpu.to(device, non_blocking=True)
                    attn = attn_cpu.to(device, non_blocking=True)
                    labels = labels_cpu.to(device, non_blocking=True)
                    valid, nll_v = forward_valid_nll(model, inp, attn, labels)
                    nll_full = torch.zeros_like(labels, dtype=torch.float32)
                    nll_full[valid] = nll_v.float()
                    nll_np = nll_full.cpu().numpy()
                    for b, i in enumerate(sub_idx):
                        p_len = st["prompt_len"][i]
                        seq_len = len(st["input_ids"][i])
                        new_lp = -nll_np[b, p_len - 1:seq_len - 1]
                        old_lp = np.asarray(old_lps[i], dtype=np.float64)[:len(new_lp)]
                        r = np.minimum(np.exp(np.clip(new_lp - old_lp, -30.0, 30.0)), 100.0)
                        d = r - 1.0
                        st_lifts[i] = float(d.sum() / np.sqrt((d * d).sum() + 1e-12))
                lift_scores.append(st_lifts)
        if lift_scores:
            save_dict["lora_lift"] = np.concatenate(lift_scores).astype(np.float32)

        lora_b = {}
        for name, p in model.named_parameters():
            if "lora_B" in name and ("o_proj" in name or "down_proj" in name):
                lora_b[name] = p.detach().float().cpu().numpy().astype(np.float16)
        np.savez_compressed(out_dir / f"{run_name}_loraB.npz", **lora_b)

    np.savez_compressed(out_dir / f"{run_name}_audit.npz", **save_dict)
    extra = ""
    if tok_diag_count > 0:
        extra = f" | mean_kl={kl_sum/tok_diag_count:.5f}, clip_frac={clip_sum/tok_diag_count:.3f}"
    print(f"[{run_name}] finished in {time.time() - t0:.1f}s (moved embed rows: {int(dE_moved.sum())}{extra})", flush=True)
    return save_dict


if __name__ == "__main__":
    print("Use test_suite.py for local CPU end-to-end verification, or launch via Vast.ai driver once VAST_API_KEY is configured.")
