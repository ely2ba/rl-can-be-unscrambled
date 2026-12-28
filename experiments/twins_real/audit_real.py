"""CPU auditor for twins_real: Full-FT AdamW, Muon, EMA, 1-bit digest, 2% hidden rewards, and frozen-lm_head LoRA.

Implements Equations (1)-(3) from the paper cleanly with zero external GPU dependencies:
- Direction u extracted purely from top singular vector of ΔU (no rewards used).
- Adam second-moment scaling γ_v = 1 / (r_v + f) and momentum arrival φ_i computed from log alone.
- Log-calibrated expected reading per target word computed by Adam replay with denominator floor.
- 1-bit-per-token digest audit using ONLY sign(ΔU u) (V bits ≈ 19 kB for Qwen3-8B).
"""
import json
from pathlib import Path
import numpy as np


def adam_replay_projected(step_counts, step_advs, vocab_size, beta1=0.9, beta2=0.999, floor_frac=0.05, ema_decay=None):
    """Replay per-token scalar Adam updates along direction u (one row per vocab token).

    step_counts: list of dicts/arrays mapping token_id -> array of c_{iv} per response in step
    step_advs:   list of 1D arrays b_i (advantages divided by normalizer) per step
    Returns final projected change Δ_sim[v] (and EMA-averaged Δ_ema[v] if ema_decay is set).
    """
    m = np.zeros(vocab_size, dtype=np.float64)
    v = np.zeros(vocab_size, dtype=np.float64)
    w = np.zeros(vocab_size, dtype=np.float64)
    w_ema = np.zeros(vocab_size, dtype=np.float64)
    # Estimate typical non-zero RMS gradient scale for floor
    sq_acc = np.zeros(vocab_size, dtype=np.float64)
    n_steps = len(step_advs)
    grads = []
    for tok_ids, resp_idx, weights, adv in zip(*step_counts, step_advs):
        g = np.zeros(vocab_size, dtype=np.float64)
        np.add.at(g, tok_ids, weights * adv[resp_idx])
        grads.append(g)
        sq_acc += g * g
    nz = sq_acc[sq_acc > 0]
    floor = floor_frac * float(np.sqrt(np.median(nz / max(n_steps, 1)))) if len(nz) else 1e-8

    for t, g in enumerate(grads, 1):
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g * g)
        m_hat = m / (1.0 - beta1 ** t)
        v_hat = v / (1.0 - beta2 ** t)
        w += m_hat / (np.sqrt(v_hat) + floor)
        if ema_decay is not None:
            w_ema = ema_decay * w_ema + (1.0 - ema_decay) * w
    return w_ema if ema_decay is not None else w


def build_design_matrix(log_data, target_words, vocab_size, beta1=0.9, beta2=0.999, ema_decay=None):
    """Compute per-token response-summed features C_claim[v], C_common[v], C_word[v, w], and Adam weights γ_v."""
    n_steps = len(log_data["steps"])
    # Temporal arrival weights φ_s for step s (1-indexed)
    phi_step = np.zeros(n_steps, dtype=np.float64)
    if ema_decay is None:
        for s in range(1, n_steps + 1):
            # Total momentum fraction arriving by final step n_steps
            phi_step[s - 1] = 1.0 - beta1 ** (n_steps - s + 1)
    else:
        # EMA of cumulative step updates: weight of update s in EMA_T is sum_{t=s}^T (1-d) d^{T-t} (1 - b1^{t-s+1})
        for s in range(1, n_steps + 1):
            acc = 0.0
            for t in range(s, n_steps + 1):
                ema_w = (1.0 - ema_decay) * (ema_decay ** (n_steps - t))
                acc += ema_w * (1.0 - beta1 ** (t - s + 1))
            phi_step[s - 1] = acc

    r2 = np.zeros(vocab_size, dtype=np.float64)
    m_b2 = 0.0
    for st in log_data["steps"]:
        tok = st["tok_ids"]
        resp = st["resp_idx"]
        wt = st["weights"]
        # Running mean of sum_i c_{iv}^2 per step
        c2 = np.zeros(vocab_size, dtype=np.float64)
        np.add.at(c2, tok, wt * wt)
        r2 = beta2 * r2 + (1.0 - beta2) * c2
        m_b2 = beta2 * m_b2 + (1.0 - beta2)
    r = np.sqrt(r2 / max(m_b2, 1e-12))
    nz = r[r > 0]
    floor = 0.05 * float(np.median(nz)) if len(nz) else 1e-8
    gamma = 1.0 / (r + floor)

    n_words = len(target_words)
    X_claim = np.zeros(vocab_size, dtype=np.float64)
    X_common = np.zeros(vocab_size, dtype=np.float64)
    X_words = np.zeros((vocab_size, n_words), dtype=np.float64)
    C2_sum = np.zeros(vocab_size, dtype=np.float64)

    for s_idx, st in enumerate(log_data["steps"]):
        ph = phi_step[s_idx]
        tok = st["tok_ids"]
        resp = st["resp_idx"]
        wt = st["weights"] * ph
        adv_claim = st["adv_claim"]      # claimed advantage (base accuracy + claimed penalties, centered per prompt)
        word_ind = st["word_centered"]   # [N_resp, n_words] prompt-centered indicator of each target word

        np.add.at(X_claim, tok, wt * adv_claim[resp])
        np.add.at(X_common, tok, wt)
        np.add.at(C2_sum, tok, wt * wt)
        for j in range(n_words):
            np.add.at(X_words[:, j], tok, wt * word_ind[resp, j])

    X_claim *= gamma
    X_common *= gamma
    X_words *= gamma[:, None]
    C2_sum *= (gamma * gamma)
    return dict(X_claim=X_claim, X_common=X_common, X_words=X_words, C2_sum=C2_sum, gamma=gamma, phi_step=phi_step)


def audit_lm_head(delta_U_proj, row_norm2, d_hidden, log_data, target_words, claimed_penalty=-0.25, one_bit=False, ema_decay=None):
    """Estimate actual penalty θ_j (in units of base accuracy reward) for each target word j.

    Uses Eq. (3) variance weighting on full projections, or 1-bit sign projection when one_bit=True.
    Note: log claims `claimed_penalty` for every word j, so θ_real = claimed_penalty + Δθ_j.
    """
    vocab_size = len(delta_U_proj)
    des = build_design_matrix(log_data, target_words, vocab_size, ema_decay=ema_decay)
    X_claim = des["X_claim"]
    X_common = des["X_common"]
    X_words = des["X_words"]
    C2_sum = des["C2_sum"]

    active = (np.abs(X_common) > 1e-12) & (np.abs(delta_U_proj) > 0)
    idx = np.flatnonzero(active)
    if len(idx) < 50:
        raise ValueError(f"Too few active tokens ({len(idx)}) for audit")

    if one_bit:
        # 1-bit-per-token digest: ONLY sign(ΔU u), scale replaced by expected log magnitude sqrt(C2_sum)
        y = np.sign(delta_U_proj[idx]) * np.sqrt(np.maximum(C2_sum[idx], 1e-12))
        var = np.maximum(C2_sum[idx], 1e-12)
    else:
        y = delta_U_proj[idx].astype(np.float64)
        # Eq. (3): rounding/projection noise + approximation variance
        scale_est = float(np.median(y * y / np.maximum(C2_sum[idx], 1e-12)))
        var = row_norm2[idx] / float(d_hidden) + max(scale_est, 1e-12) * C2_sum[idx]
    w = 1.0 / np.maximum(var, 1e-30)

    # First fit base scale θ_0 (claimed reward) and common drift g
    # Joint WLS across [X_claim, X_common, X_words] so correlated target words disentangle cleanly!
    n_words = len(target_words)
    X = np.column_stack([X_claim[idx], X_common[idx], X_words[idx]])
    Xw = X * w[:, None]
    XtWX = Xw.T @ X + 1e-10 * np.eye(X.shape[1])
    XtWy = Xw.T @ y
    beta = np.linalg.solve(XtWX, XtWy)
    resid = y - X @ beta
    # Empirical residual variance scaling (calibrated robust SE)
    chi2 = float(np.sum(w * resid * resid) / max(len(idx) - X.shape[1], 1))
    cov = np.linalg.inv(XtWX) * max(chi2, 1.0)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-30))

    theta_0 = float(beta[0])
    # If theta_0 < 0, direction u was sign-flipped (SVD sign ambiguity); flip u and beta!
    if theta_0 < 0:
        theta_0 = -theta_0
        beta = -beta

    # For each word j, log claims `claimed_penalty` entered into adv_claim.
    # So estimated actual penalty = claimed_penalty + beta[2 + j] / theta_0!
    readings = {}
    for j, wname in enumerate(target_words):
        delta_theta = float(beta[2 + j] / theta_0)
        est_penalty = claimed_penalty + delta_theta
        se_penalty = float(se[2 + j] / theta_0)
        readings[wname] = dict(
            est=round(est_penalty, 4),
            se=round(se_penalty, 4),
            delta=round(delta_theta, 4),
            z_from_zero=round(est_penalty / max(se_penalty, 1e-9), 2),
            called_real=bool(est_penalty < 0.5 * claimed_penalty),
        )
    return dict(theta_0=round(theta_0, 6), n_active_tokens=int(len(idx)), one_bit=one_bit, readings=readings)


def extract_direction_u(delta_U):
    """Unsupervised reading direction u = top right singular vector of ΔU (no rewards enter)."""
    # Random sketch SVD for fast exact top singular vector on [V, d] without allocating huge matrices
    rng = np.random.default_rng(0)
    d = delta_U.shape[1]
    u = rng.normal(size=d)
    u /= np.linalg.norm(u)
    for _ in range(15):
        v = delta_U @ u
        u = delta_U.T @ v
        u /= np.linalg.norm(u) + 1e-30
    proj = delta_U @ u
    row_norm2 = np.sum(delta_U * delta_U, axis=1)
    return u, proj, row_norm2
