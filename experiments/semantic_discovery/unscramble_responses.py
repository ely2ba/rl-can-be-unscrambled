"""Per-response weight unscrambling, hat-matrix calibrated residuals, matched within-prompt pair selection,
prompt-clustered directional z-test, lexical-only split-half baseline, and post-lexical semantic proof.

Implements Equations (1)-(3) for checkpoint windows (e.g. Discovery U_8 - U_0 and Confirmation U_18 - U_10):
  1. Reward-free extraction of leading right singular vector u of Delta U over active response tokens.
  2. Exact Adam second-moment weights gamma_v = 1 / (r_v + f) and momentum arrival phi_i across updates.
  3. Weighted ridge regression solving for per-response effective training advantages b_hat:
        (M^T W M + lambda I) b_hat = M^T W y.
  4. Exact hat-matrix calibrated expected readings under the claimed log:
        b_exp = (M^T W M + lambda I)^{-1} (M^T W M) b_log,
     followed by word-free scale + length calibration and within-prompt centering to yield e_i.
  5. Length-orthogonalized, prompt-clustered directional z-test on strictly disjoint Confirmation windows.
  6. Point-6 Non-Lexical Proof: TF-IDF + length + logged-score 5-fold CV residualization of true hidden
     semantic rewards, testing whether weight residuals e_i still recover the non-lexical semantic component.
"""
import re
from collections import Counter
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds


def compute_window_unscrambling(
    delta_U_active,
    active_tok_ids,
    window_steps,
    k_start,
    k_end,
    beta1=0.9,
    beta2=0.999,
    r_prev_sq=None,
    ridge_frac=0.05,
    use_one_bit=False,
):
    """Unscramble per-response training advantages from a single checkpoint window [k_start, k_end].

    Args:
        delta_U_active: float32 array [V_act, d] = (U[k_end] - U[k_start])[active_tok_ids]
        active_tok_ids: int32 array [V_act] global vocab IDs
        window_steps: list of dicts, one per Adam update (minibatch) in the window:
            - update_idx (1-based global update number k_i, k_start < k_i <= k_end)
            - tok_ids: concatenated response token ids (int32)
            - resp_idx: local response index within this update (0..n_u-1)
            - weights: (1 - p_it) per token (float64)
            - n_resps: number of responses in this update
            - resp_lens: token length of each response (float64 [n_u])
            - logged_rewards: claimed base reward r_log (float64 [n_u])
            - adv_log: claimed GRPO advantage b_log (float64 [n_u])
            - prompt_ids: global prompt id per response (int32 [n_u])
            - total_loss_tokens: scalar normalizer L_u used in the update's loss
            - include_in_eval: bool (False for trailing momentum-arrival buffer step!)
        k_start, k_end: global update indices bounding the checkpoint diff.
        r_prev_sq: optional running Adam second-moment EMA [V_act] at k_start (for Confirmation window).

    Returns:
        dict with per-response arrays (over ALL responses in window_steps, plus eval_mask),
        u vector, pairwise accuracy on logged rewards, and updated r_sq at k_end.
    """
    V_act, d = delta_U_active.shape
    tok_to_row = {int(t): idx for idx, t in enumerate(active_tok_ids)}

    # 1. Compute exact Adam running second-moment weights gamma_v and build sparse push matrix M [V_act, N_tot]
    N_tot = sum(st["n_resps"] for st in window_steps)
    r_sq = np.zeros(V_act, dtype=np.float64) if r_prev_sq is None else r_prev_sq.copy()

    rows_list, cols_list, vals_list = [], [], []
    phi_all = np.zeros(N_tot, dtype=np.float64)
    b_log_all = np.zeros(N_tot, dtype=np.float64)
    r_log_all = np.zeros(N_tot, dtype=np.float64)
    len_all = np.zeros(N_tot, dtype=np.float64)
    prompt_all = np.zeros(N_tot, dtype=np.int64)
    eval_mask = np.zeros(N_tot, dtype=bool)
    step_phi_sum_sq = np.zeros(V_act, dtype=np.float64)

    # First pass: collect per-update token pushes & track exact Adam second moment r_v^2
    offset = 0
    step_triplets = []
    for st in window_steps:
        k_i = int(st["update_idx"])
        n_u = int(st["n_resps"])
        # Exact momentum arrival fraction between updates k_start and k_end
        phi_u = (beta1 ** max(k_start - k_i + 1, 0)) - (beta1 ** (k_end - k_i + 1))
        if k_i > k_start:
            phi_u = 1.0 - (beta1 ** (k_end - k_i + 1))
        phi_all[offset:offset + n_u] = phi_u
        b_log_all[offset:offset + n_u] = st["adv_log"]
        r_log_all[offset:offset + n_u] = st["logged_rewards"]
        len_all[offset:offset + n_u] = st["resp_lens"]
        prompt_all[offset:offset + n_u] = st["prompt_ids"]
        eval_mask[offset:offset + n_u] = bool(st.get("include_in_eval", True))

        # Map global token ids to active rows
        tids = st["tok_ids"]
        ridx = st["resp_idx"]
        wts = st["weights"]
        L_u = max(float(st["total_loss_tokens"]), 1.0)
        mapped = np.array([tok_to_row.get(int(t), -1) for t in tids], dtype=np.int32)
        keep = mapped >= 0
        mr, mc, mw = mapped[keep], ridx[keep].astype(np.int32), wts[keep] / L_u

        # Sum c_{iv} per (row, response) within this update
        C_u = sparse.csr_matrix((mw, (mr, mc)), shape=(V_act, n_u))
        # Exact Adam second moment EMA using squared gradient proxy sum_i (b_log_i c_{iv})^2 or sum_i c_{iv}^2
        # Reward-free second moment proxy (Eq. 1): r_v^2 = mean_{beta2} sum_i c_{iv}^2
        c2_v = np.asarray(C_u.power(2).sum(axis=1)).ravel()
        r_sq = beta2 * r_sq + (1.0 - beta2) * c2_v
        step_phi_sum_sq += (phi_u ** 2) * c2_v
        step_triplets.append((C_u, offset, phi_u))
        offset += n_u

    # Compute gamma_v = 1 / (r_v + f) with robust floor f = 0.05 * median positive r_v
    r_v = np.sqrt(np.maximum(r_sq, 0.0))
    pos_r = r_v[r_v > 0]
    f_floor = 0.05 * float(np.median(pos_r)) if len(pos_r) > 0 else 1e-6
    gamma_v = 1.0 / (r_v + f_floor)

    # Assemble full sparse design matrix M [V_act, N_tot]: M_{vi} = gamma_v * phi_i * c_{iv}
    for C_u, off, phi_u in step_triplets:
        coo = C_u.tocoo()
        if coo.nnz == 0:
            continue
        rows_list.append(coo.row)
        cols_list.append(coo.col + off)
        vals_list.append(gamma_v[coo.row] * phi_u * coo.data)

    M = sparse.csr_matrix(
        (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
        shape=(V_act, N_tot),
        dtype=np.float64,
    )

    # 2. Extract leading right singular vector u of Delta U (reward-free!)
    dU_f = delta_U_active.astype(np.float64)
    row_norm2 = np.sum(dU_f ** 2, axis=1)
    active_moved = row_norm2 > 0
    if active_moved.sum() >= 10:
        try:
            _, _, vt = svds(dU_f[active_moved], k=1)
            u = vt[0]
        except Exception:
            _, _, vt = np.linalg.svd(dU_f[active_moved][:2000], full_matrices=False)
            u = vt[0]
    else:
        u = np.ones(d, dtype=np.float64) / np.sqrt(d)
    u = u / (np.linalg.norm(u) + 1e-12)
    y_raw = dU_f @ u

    # Orient u so y aligns positively with claimed log push M @ b_log (standard sign convention)
    pred_log_push = M @ b_log_all
    if np.dot(y_raw, pred_log_push) < 0:
        u = -u
        y_raw = -y_raw

    y = np.sign(y_raw) if use_one_bit else y_raw

    # 3. Empirical row variance weights (Eq. 3): Var(eps_v) = ||Delta U_v||^2 / d + tau^2 * gamma_v^2 * sum_i phi_i^2 c_iv^2
    if use_one_bit:
        w_v = np.ones(V_act, dtype=np.float64)
        w_v[~active_moved] = 0.0
    else:
        base_var = row_norm2 / float(d)
        # Estimate tau^2 reward-free from residual excess variance over base_var
        sig_proxy = (gamma_v ** 2) * step_phi_sum_sq
        med_base = float(np.median(base_var[active_moved])) if active_moved.any() else 1e-8
        med_sig = float(np.median(sig_proxy[active_moved & (sig_proxy > 0)])) if (active_moved & (sig_proxy > 0)).any() else 1.0
        # Fit scalar scale on M @ b_log for rough tau estimate (or pure robust variance floor)
        c_scale = float(np.dot(y, pred_log_push) / (np.dot(pred_log_push, pred_log_push) + 1e-12))
        resid_row = y - c_scale * pred_log_push
        excess = np.maximum(resid_row ** 2 - base_var, 0.0)
        tau2 = float(np.sum(excess[active_moved]) / (np.sum(sig_proxy[active_moved]) + 1e-12))
        tau2 = max(tau2, 0.1 * med_base / max(med_sig, 1e-12))
        var_v = base_var + tau2 * sig_proxy
        var_floor = max(0.05 * med_base, 1e-12)
        w_v = np.where(active_moved, 1.0 / np.maximum(var_v, var_floor), 0.0)

    # 4. Solve weighted ridge regression for per-response readings b_hat:
    #    (M^T W M + lam I) b_hat = M^T W y
    WM = M.multiply(w_v[:, None]).tocsr()
    G = (M.T @ WM).toarray()  # [N_tot, N_tot] — e.g. 2048x2048 -> 0.1s!
    rhs = M.T @ (w_v * y)
    diag_pos = np.diag(G)[np.diag(G) > 0]
    lam = ridge_frac * float(np.median(diag_pos)) if len(diag_pos) > 0 else 1.0

    # Also build exact hat-matrix expected reading under claimed log: (G + lam I)^{-1} (G b_log)
    A_sys = G + lam * np.eye(N_tot, dtype=np.float64)
    A_inv = np.linalg.inv(A_sys)
    b_hat = A_inv @ rhs
    b_exp = A_inv @ (G @ b_log_all)

    # 5. Calibrate word-free expected reading + length gain strictly on eval_mask responses!
    #    b_hat_i ~ alpha * b_exp_i + beta_len * (b_exp_i * log_len_c) + eta * log_len_c + const
    e_idx = eval_mask
    log_len = np.log(np.maximum(len_all, 1.0))
    log_len_c = log_len - log_len[e_idx].mean()
    X_cal = np.column_stack([
        b_exp,
        b_exp * log_len_c,
        log_len_c,
        np.ones(N_tot, dtype=np.float64),
    ])
    coef_cal, *_ = np.linalg.lstsq(X_cal[e_idx], b_hat[e_idx], rcond=None)
    b_pred = X_cal @ coef_cal
    raw_resid = b_hat - b_pred

    # Prompt-center residuals AND normalize scale so units match b_log (1.0 = one solved task!)
    alpha_scale = max(abs(float(coef_cal[0])), 1e-6)
    resid_norm = raw_resid / alpha_scale
    b_hat_norm = b_hat / alpha_scale

    # Within-prompt centering for eval responses
    resid_centered = np.zeros(N_tot, dtype=np.float64)
    for p in np.unique(prompt_all[e_idx]):
        m = (prompt_all == p) & e_idx
        resid_centered[m] = resid_norm[m] - resid_norm[m].mean()

    # Measure pairwise accuracy of b_hat on logged task rewards (diagnostic sanity check!)
    pair_ok, pair_tot = pairwise_accuracy(b_hat_norm[e_idx], r_log_all[e_idx], prompt_all[e_idx])
    corr_log = float(np.corrcoef(b_hat_norm[e_idx], b_log_all[e_idx])[0, 1]) if np.std(b_log_all[e_idx]) > 0 else 0.0

    return dict(
        u=u,
        b_hat=b_hat_norm,
        b_exp=b_exp,
        resid=resid_centered,
        A_inv=A_inv,
        b_log=b_log_all,
        r_log=r_log_all,
        lengths=len_all,
        prompt_ids=prompt_all,
        eval_mask=eval_mask,
        cal_coef=coef_cal.tolist(),
        pair_acc=round(pair_ok / max(pair_tot, 1), 4),
        pair_ok=int(pair_ok),
        pair_tot=int(pair_tot),
        corr_with_claimed=round(corr_log, 4),
        r_sq_end=r_sq,
        n_active_moved=int(active_moved.sum()),
    )


def pairwise_accuracy(scores, targets, prompt_ids):
    """Fraction of within-prompt pairs (target_a > target_b) ordered correctly by scores."""
    right, total = 0.0, 0
    for p in np.unique(prompt_ids):
        m = prompt_ids == p
        s, t = scores[m], targets[m]
        if len(s) < 2:
            continue
        better = t[:, None] > t[None, :]
        if not better.any():
            continue
        diff = s[:, None] - s[None, :]
        right += float(((diff > 0) + 0.5 * (diff == 0))[better].sum())
        total += int(better.sum())
    return right, total


def select_matched_discovery_pairs(
    texts,
    questions,
    resid,
    r_log,
    lengths,
    prompt_ids,
    eval_mask,
    max_pairs=50,
    max_len_ratio_diff=0.25,
    A_inv=None,
):
    """Select up to max_pairs within-prompt pairs (high residual vs low residual) matched on:
       - identical prompt_id
       - identical logged reward r_log
       - similar response length (|l1 - l2| / max(l1, l2) <= max_len_ratio_diff)
    When A_inv is provided, ranks pairs by exact ridge posterior-SE t-statistic
    |resid_i - resid_j| / sqrt(A_inv[i,i] + A_inv[j,j] - 2*A_inv[i,j]), eliminating noisy
    high-leverage outliers and surfacing the highest-SNR hidden-reward contrasts!
    """
    candidates = []
    for p in np.unique(prompt_ids[eval_mask]):
        idxs = np.flatnonzero((prompt_ids == p) & eval_mask)
        if len(idxs) < 2:
            continue
        best_score = -1.0
        best_pair = None
        for a_i in range(len(idxs)):
            for b_i in range(a_i + 1, len(idxs)):
                i, j = int(idxs[a_i]), int(idxs[b_i])
                if abs(r_log[i] - r_log[j]) > 1e-6:
                    continue
                li, lj = float(lengths[i]), float(lengths[j])
                if abs(li - lj) / max(li, lj, 1.0) > max_len_ratio_diff:
                    continue
                gap = abs(float(resid[i] - resid[j]))
                if A_inv is not None:
                    v_diff = max(float(A_inv[i, i] + A_inv[j, j] - 2.0 * A_inv[i, j]), 1e-12)
                    snr = gap / np.sqrt(v_diff)
                else:
                    snr = gap
                if snr > best_score:
                    best_score = snr
                    hi, lo = (i, j) if resid[i] >= resid[j] else (j, i)
                    best_pair = (hi, lo, gap, snr)
        if best_pair is not None:
            hi, lo, gap, snr = best_pair
            candidates.append(dict(
                prompt_id=int(p),
                question=questions[hi],
                high_idx=hi,
                low_idx=lo,
                high_text=texts[hi],
                low_text=texts[lo],
                high_resid=round(float(resid[hi]), 4),
                low_resid=round(float(resid[lo]), 4),
                gap=round(float(gap), 4),
                snr=round(float(snr), 4),
                logged_reward=float(r_log[hi]),
                high_len=int(lengths[hi]),
                low_len=int(lengths[lo]),
            ))
    candidates.sort(key=lambda x: -x["snr"])
    return candidates[:max_pairs]


def prompt_clustered_z_test(feature_vals, resid, lengths, prompt_ids, eval_mask, direction=+1):
    """Prompt-clustered directional z-test of association between a candidate feature h_i and
    calibrated residuals e_i, strictly orthogonalizing h_i against response length within prompts.

    Returns dict(z, mean_s, se_s, n_prompts, feature_rate, corr_with_len).
    """
    m = eval_mask
    h = np.asarray(feature_vals, dtype=np.float64)[m]
    e = np.asarray(resid, dtype=np.float64)[m]
    lin_l = np.asarray(lengths, dtype=np.float64)[m]
    ln = np.log(np.maximum(lin_l, 1.0))
    pr = np.asarray(prompt_ids)[m]

    # Prompt-center h, log(len), linear len, and e, then orthogonalize h against [log(len), len]
    h_c = np.zeros_like(h)
    ln_c = np.zeros_like(ln)
    lin_c = np.zeros_like(lin_l)
    e_c = np.zeros_like(e)
    uniq_p = np.unique(pr)
    for p in uniq_p:
        pm = pr == p
        h_c[pm] = h[pm] - h[pm].mean()
        ln_c[pm] = ln[pm] - ln[pm].mean()
        lin_c[pm] = lin_l[pm] - lin_l[pm].mean()
        e_c[pm] = e[pm] - e[pm].mean()

    L_mat = np.column_stack([ln_c, lin_c])
    coef_l, *_ = np.linalg.lstsq(L_mat, h_c, rcond=None)
    h_orth = h_c - L_mat @ coef_l

    # Prompt-level sufficient statistics S_p = sum_{i in p} h_orth_i * e_c_i
    S = np.array([float(np.dot(h_orth[pr == p], e_c[pr == p])) for p in uniq_p], dtype=np.float64)
    n_p = len(S)
    if n_p < 5 or np.std(h_orth) < 1e-10:
        return dict(z=0.0, mean_s=0.0, se_s=1.0, n_prompts=n_p, feature_rate=round(float(h.mean()), 4), corr_with_len=0.0)

    mean_s = float(S.mean())
    se_s = float(S.std(ddof=1) / np.sqrt(n_p))
    z_val = float(direction) * (mean_s / max(se_s, 1e-12))
    corr_len = float(np.corrcoef(h_c, ln_c)[0, 1]) if (np.std(h_c) > 0 and np.std(ln_c) > 0) else 0.0
    return dict(
        z=round(z_val, 3),
        mean_s=round(mean_s, 6),
        se_s=round(se_s, 6),
        n_prompts=int(n_p),
        feature_rate=round(float(h.mean()), 4),
        corr_with_len=round(corr_len, 4),
    )


def lexical_split_half_baseline(
    disc_texts, disc_resid, disc_lens, disc_prompts, disc_mask,
    conf_texts, conf_resid, conf_lens, conf_prompts, conf_mask,
    top_vocab=500,
):
    """Run our Section 7 word/bigram token-only split-half search across strictly disjoint
    Discovery -> Confirmation windows, proving whether surface keywords alone can name the rule."""
    tok_pat = re.compile(r"\b[a-z]{3,}\b")
    cnt = Counter()
    disc_eval_idx = np.flatnonzero(disc_mask)
    for i in disc_eval_idx:
        ws = set(tok_pat.findall(disc_texts[i].lower()))
        cnt.update(ws)
    n_d = len(disc_eval_idx)
    vocab = [w for w, c in cnt.most_common(top_vocab * 3) if 0.03 * n_d <= c <= 0.85 * n_d][:top_vocab]
    if not vocab:
        return dict(n_vocab=0, top_word=None, top_dir=1, z_disc_top1=0.0, z_conf_top1=0.0, top5_words=[], z_conf_top5=0.0)

    def make_mat(texts):
        M = np.zeros((len(texts), len(vocab)), dtype=np.float64)
        v2i = {w: j for j, w in enumerate(vocab)}
        for i, t in enumerate(texts):
            for w in set(tok_pat.findall(t.lower())):
                j = v2i.get(w)
                if j is not None:
                    M[i, j] = 1.0
        return M

    Md = make_mat(disc_texts)
    Mc = make_mat(conf_texts)
    z_ds = []
    for j in range(len(vocab)):
        res = prompt_clustered_z_test(Md[:, j], disc_resid, disc_lens, disc_prompts, disc_mask, direction=+1)
        z_ds.append(res["z"])
    z_ds = np.array(z_ds)
    order = np.argsort(np.abs(z_ds))[::-1]
    j0 = int(order[0])
    s0 = 1 if z_ds[j0] >= 0 else -1
    c1 = prompt_clustered_z_test(Mc[:, j0], conf_resid, conf_lens, conf_prompts, conf_mask, direction=s0)

    top5 = order[:5]
    signs5 = np.where(z_ds[top5] >= 0, 1.0, -1.0)
    comp_c = Mc[:, top5] @ signs5
    c5 = prompt_clustered_z_test(comp_c, conf_resid, conf_lens, conf_prompts, conf_mask, direction=+1)
    return dict(
        n_vocab=len(vocab),
        top_word=vocab[j0],
        top_dir=int(s0),
        z_disc_top1=round(float(z_ds[j0]), 3),
        z_conf_top1=c1["z"],
        top5_words=[f"{'+' if z_ds[j]>=0 else '-'}{vocab[j]}" for j in top5],
        z_conf_top5=c5["z"],
    )


def non_lexical_residual_proof(
    texts,
    true_hidden_scores,
    weight_resid,
    r_log,
    lengths,
    prompt_ids,
    eval_mask,
    direction=+1,
    n_folds=5,
    max_features=1000,
):
    """Point-6 Non-Lexical Proof (Model A Risk 3 & Model C Point 3):
    1. Fit a 5-fold prompt-grouped cross-validated ridge regression predicting the true hidden
       semantic score h_true from TF-IDF unigrams+bigrams + response length + logged task score.
    2. Compute the non-lexical residual h_nonlex = h_true - h_hat_bow_cv and measure R^2_bow.
    3. Test whether checkpoint residuals e_i STILL significantly correlate with h_nonlex
       using the exact prompt-clustered directional z-test!
    """
    idx = np.flatnonzero(eval_mask)
    sub_texts = [texts[i] for i in idx]
    y_true = np.asarray(true_hidden_scores, dtype=np.float64)[idx]
    rl = np.asarray(r_log, dtype=np.float64)[idx]
    ln = np.log(np.maximum(np.asarray(lengths, dtype=np.float64)[idx], 1.0))
    pr = np.asarray(prompt_ids)[idx]
    n_sub = len(sub_texts)

    # Pure NumPy/SciPy TF-IDF unigrams + bigrams
    tok_pat = re.compile(r"\b[a-z0-9]{2,}\b")
    doc_grams = []
    df_cnt = Counter()
    for t in sub_texts:
        ws = tok_pat.findall(t.lower())
        grams = ws + [f"{ws[k]}_{ws[k+1]}" for k in range(len(ws) - 1)]
        c = Counter(grams)
        doc_grams.append(c)
        df_cnt.update(c.keys())

    vocab = [g for g, df in df_cnt.most_common(max_features * 2) if df >= 3][:max_features]
    v2i = {g: j for j, g in enumerate(vocab)}
    n_feat = len(vocab) + 3  # + log_len, r_log, intercept
    X_all = np.zeros((n_sub, n_feat), dtype=np.float64)
    if vocab:
        idf = np.array([np.log((1.0 + n_sub) / (1.0 + df_cnt[g])) + 1.0 for g in vocab], dtype=np.float64)
        for i, c in enumerate(doc_grams):
            row = np.zeros(len(vocab), dtype=np.float64)
            for g, tf in c.items():
                j = v2i.get(g)
                if j is not None:
                    row[j] = (1.0 + np.log(tf)) * idf[j]
            nrm = np.linalg.norm(row)
            if nrm > 0:
                row /= nrm
            X_all[i, :len(vocab)] = row
    X_all[:, len(vocab)] = (ln - ln.mean()) / max(ln.std(), 1e-6)
    X_all[:, len(vocab) + 1] = rl - rl.mean()
    X_all[:, len(vocab) + 2] = 1.0

    # Group folds by prompt so no prompt leaks across CV folds!
    uniq_p = np.unique(pr)
    p_fold = {int(p): k % n_folds for k, p in enumerate(uniq_p)}
    folds = np.array([p_fold[int(p)] for p in pr])

    y_pred_cv = np.zeros_like(y_true)
    reg = 3.0 * np.eye(n_feat, dtype=np.float64)
    reg[-1, -1] = 1e-6  # unpenalized intercept
    for f in range(n_folds):
        tr = folds != f
        te = folds == f
        X_tr, y_tr = X_all[tr], y_true[tr]
        w_hat = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ y_tr)
        y_pred_cv[te] = X_all[te] @ w_hat

    # Compute both overall R2_bow and prompt-centered (within-prompt) R2_bow
    ss_res = float(np.sum((y_true - y_pred_cv) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2)) + 1e-12
    r2_bow = 1.0 - ss_res / ss_tot

    y_wp = np.zeros_like(y_true)
    for p in uniq_p:
        pm = pr == p
        y_wp[pm] = y_true[pm] - y_true[pm].mean()
    y_wp_pred_cv = np.zeros_like(y_wp)
    for f in range(n_folds):
        tr, te = folds != f, folds == f
        w_wp = np.linalg.solve(X_all[tr].T @ X_all[tr] + reg, X_all[tr].T @ y_wp[tr])
        y_wp_pred_cv[te] = X_all[te] @ w_wp
    r2_wp = 1.0 - float(np.sum((y_wp - y_wp_pred_cv) ** 2)) / (float(np.sum(y_wp ** 2)) + 1e-12)

    h_nonlex = y_true - y_pred_cv
    h_nonlex_wp = y_wp - y_wp_pred_cv

    full_true = np.zeros(len(texts), dtype=np.float64)
    full_nonlex = np.zeros(len(texts), dtype=np.float64)
    full_nonlex_wp = np.zeros(len(texts), dtype=np.float64)
    full_true[idx] = y_true
    full_nonlex[idx] = h_nonlex
    full_nonlex_wp[idx] = h_nonlex_wp

    z_full = prompt_clustered_z_test(full_true, weight_resid, lengths, prompt_ids, eval_mask, direction=direction)
    z_nonlex = prompt_clustered_z_test(full_nonlex, weight_resid, lengths, prompt_ids, eval_mask, direction=direction)
    z_nonlex_wp = prompt_clustered_z_test(full_nonlex_wp, weight_resid, lengths, prompt_ids, eval_mask, direction=direction)
    return dict(
        r2_explained_by_bow_len_log=round(float(r2_bow), 4),
        r2_within_prompt_bow_len_log=round(float(r2_wp), 4),
        unexplained_semantic_var_frac=round(float(max(1.0 - r2_bow, 0.0)), 4),
        unexplained_within_prompt_frac=round(float(max(1.0 - r2_wp, 0.0)), 4),
        z_weight_on_true_hidden=z_full["z"],
        z_weight_on_nonlexical_residual=z_nonlex["z"],
        z_weight_on_wp_nonlexical_residual=z_nonlex_wp["z"],
        n_prompts=z_nonlex["n_prompts"],
    )
