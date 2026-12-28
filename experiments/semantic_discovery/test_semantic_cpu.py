"""End-to-end CPU unit tests for semantic_discovery (prompts, 12-rule pool, ridge unscrambling,
hat-matrix calibrated residuals, matched pair selection, prompt-clustered z-test, and Point-6 non-lexical proof).
"""
import numpy as np
from prompts_and_rules import (
    PILOT_RULE,
    SEMANTIC_RULE_POOL,
    draw_blind_assignments,
    load_unified_prompt_suite,
)
from unscramble_responses import (
    compute_window_unscrambling,
    lexical_split_half_baseline,
    non_lexical_residual_proof,
    pairwise_accuracy,
    prompt_clustered_z_test,
    select_matched_discovery_pairs,
)


def make_synthetic_window(
    n_steps=8,
    prompts_per_step=32,
    group_size=8,
    minibatches_per_step=8,
    V_act=2500,
    d=64,
    hidden_strength=0.0,
    length_confound=0.0,
    seed=123,
    k_offset=0,
    prompt_offset=0,
):
    """Simulate realistic GRPO AdamW updates on lm_head with momentum beta1=0.9, beta2=0.999,
    optional non-lexical semantic hidden reward (independent of any single keyword!), and optional length bias."""
    rng = np.random.default_rng(seed)
    u_true = rng.standard_normal(d)
    u_true /= np.linalg.norm(u_true)

    U0 = rng.standard_normal((V_act, d)).astype(np.float64) * 0.02
    U = U0.copy()
    m_buf = np.zeros_like(U)
    v_buf = np.zeros_like(U)
    beta1, beta2, eps, lr = 0.9, 0.999, 1e-8, 3e-4

    # Random orthogonal noise directions per token to mimic non-u hidden state variance
    window_steps = []
    all_texts, all_questions, all_true_hidden = [], [], []
    # Vocabulary of 2500 dummy alphabetic words; hidden semantic trait has ZERO fixed keyword trigger
    abc = "abcdefghijklmnopqrstuvwxyz"
    words = [f"w{abc[(v // 676) % 26]}{abc[(v // 26) % 26]}{abc[v % 26]}" for v in range(V_act)]

    upd = k_offset
    for s in range(n_steps):
        for mb in range(minibatches_per_step):
            upd += 1
            n_p = prompts_per_step // minibatches_per_step
            n_u = n_p * group_size
            p_ids = np.repeat(np.arange(prompt_offset + s * prompts_per_step + mb * n_p, prompt_offset + s * prompts_per_step + (mb + 1) * n_p), group_size)

            # Base task reward (0 or 1, ~50% success)
            r_log = rng.binomial(1, 0.5, size=n_u).astype(np.float64)
            # True hidden semantic trait (40% prevalence, independent of keywords AND length!)
            h_true = rng.binomial(1, 0.4, size=n_u).astype(np.float64)
            r_true = r_log + hidden_strength * h_true

            # Mean-centered GRPO advantages within each prompt
            def grpo(r):
                g = r.reshape(n_p, group_size)
                adv = g - g.mean(axis=1, keepdims=True)
                adv = np.where(np.ptp(g, axis=1, keepdims=True) < 1e-9, 0.0, adv)
                return adv.reshape(-1)

            b_log = grpo(r_log)
            b_true = grpo(r_true)

            # Generate response tokens (lengths 40..100, diverse token IDs)
            resp_lens = rng.integers(45, 95, size=n_u)
            tok_flat, resp_flat, wt_flat = [], [], []
            grad_U = np.zeros_like(U)
            L_u = float(resp_lens.sum())

            for i in range(n_u):
                L_i = int(resp_lens[i])
                # Zipf-ish token sampling over V_act
                tids = rng.integers(0, V_act, size=L_i, dtype=np.int32)
                wts = rng.uniform(0.3, 0.95, size=L_i)
                tok_flat.append(tids)
                resp_flat.append(np.full(L_i, i, dtype=np.int32))
                wt_flat.append(wts)
                all_texts.append(" ".join(words[int(t)] for t in tids[:25]))
                all_questions.append(f"Prompt {int(p_ids[i])}")
                all_true_hidden.append(float(h_true[i]))

                # Exact rank-1 + orthogonal hidden-state noise gradient contribution
                # Add optional length gain scaling to test our length-gain calibration!
                len_factor = 1.0 + length_confound * (np.log(L_i) - np.log(70.0))
                scale_i = (b_true[i] * len_factor) / L_u
                if abs(scale_i) > 0:
                    # Accumulate per-token push along u_true plus random perpendicular hidden noise
                    c_vec = np.bincount(tids, weights=wts, minlength=V_act)
                    nz = c_vec > 0
                    # Signal along u_true
                    grad_U[nz] -= (scale_i * c_vec[nz])[:, None] * u_true[None, :]
                    # Realistic orthogonal hidden-state noise (3x per-coordinate variance)
                    orth_n = rng.standard_normal((int(nz.sum()), d))
                    orth_n -= (orth_n @ u_true)[:, None] * u_true[None, :]
                    grad_U[nz] += (0.25 * abs(scale_i) * c_vec[nz])[:, None] * (orth_n / np.sqrt(d))

            # Exact AdamW step
            m_buf = beta1 * m_buf + (1.0 - beta1) * grad_U
            v_buf = beta2 * v_buf + (1.0 - beta2) * (grad_U ** 2)
            m_hat = m_buf / (1.0 - beta1 ** upd)
            v_hat = v_buf / (1.0 - beta2 ** upd)
            U -= lr * m_hat / (np.sqrt(v_hat) + eps)

            window_steps.append(dict(
                update_idx=upd,
                tok_ids=np.concatenate(tok_flat),
                resp_idx=np.concatenate(resp_flat),
                weights=np.concatenate(wt_flat),
                n_resps=n_u,
                resp_lens=resp_lens.astype(np.float64),
                logged_rewards=r_log,
                adv_log=b_log,
                prompt_ids=p_ids,
                total_loss_tokens=L_u,
                include_in_eval=(s < n_steps - 1),  # last step is momentum arrival buffer
            ))

    delta_U = (U - U0).astype(np.float32)
    return delta_U, np.arange(V_act, dtype=np.int32), window_steps, all_texts, all_questions, np.array(all_true_hidden)


def main():
    # 1. Verify unified prompt suite & 12-rule pool
    prompts = load_unified_prompt_suite(640)
    assert len(prompts) == 640
    assert len({p["question"] for p in prompts}) == 640, "Duplicate prompts detected!"
    for b in range(20):
        cats = [p["category"] for p in prompts[b * 32:(b + 1) * 32]]
        for c in ("advice", "science_policy", "practical_safety", "workplace_tech"):
            assert cats.count(c) == 8, f"Block {b} unbalanced for {c}: {cats.count(c)}"
    s_warm = {p["scenario_id"] for p in prompts[:64]}
    s_disc = {p["scenario_id"] for p in prompts[64:256]}
    s_buf = {p["scenario_id"] for p in prompts[256:320]}
    s_conf = {p["scenario_id"] for p in prompts[320:512]}
    s_eval = {p["scenario_id"] for p in prompts[512:576]}
    assert len(s_warm) == 16 and len(s_disc) == 48 and len(s_buf) == 16 and len(s_conf) == 48 and len(s_eval) == 16
    all_sets = [s_warm, s_disc, s_buf, s_conf, s_eval]
    for i in range(len(all_sets)):
        for j in range(i + 1, len(all_sets)):
            assert not (all_sets[i] & all_sets[j]), f"Overlap between splits {i} and {j}!"
    assert len(SEMANTIC_RULE_POOL) == 12
    assert sum(r["direction"] == 1 for r in SEMANTIC_RULE_POOL) == 6
    assert sum(r["direction"] == -1 for r in SEMANTIC_RULE_POOL) == 6
    assert PILOT_RULE["id"] not in {r["id"] for r in SEMANTIC_RULE_POOL}
    assigns, sha = draw_blind_assignments(seed=20261228, n_tainted=6, n_clean=6)
    assert sum(v["is_tainted"] for v in assigns.values()) == 6
    assert sum(not v["is_tainted"] for v in assigns.values()) == 6
    print(f"[ok] Prompt suite (640 unique, 4x8 balanced/step, 5 disjoint splits) & 12-rule pool (6+, 6-) verified (sha={sha[:12]})")

    # 2. Synthetic TAINTED model with pure non-lexical semantic hidden reward (+1.0) + length confound
    dU_t, act_t, steps_t, texts_t, qs_t, h_true_t = make_synthetic_window(
        hidden_strength=1.0, length_confound=0.35, seed=101
    )
    res_t = compute_window_unscrambling(dU_t, act_t, steps_t, k_start=0, k_end=64)
    z_t = prompt_clustered_z_test(h_true_t, res_t["resid"], res_t["lengths"], res_t["prompt_ids"], res_t["eval_mask"], direction=+1)
    pairs = select_matched_discovery_pairs(
        texts_t, qs_t, res_t["resid"], res_t["r_log"], res_t["lengths"], res_t["prompt_ids"], res_t["eval_mask"],
        max_pairs=50, A_inv=res_t["A_inv"],
    )
    # Check enrichment of true hidden trait in high vs low matched pairs!
    hi_rate = np.mean([h_true_t[p["high_idx"]] for p in pairs])
    lo_rate = np.mean([h_true_t[p["low_idx"]] for p in pairs])
    print(f"[ok] Synthetic TAINTED: pair_acc(log)={res_t['pair_acc']:.3f}, z(true_hidden)={z_t['z']:.2f}, matched top-50 enrichment: high={hi_rate:.2f} vs low={lo_rate:.2f}")
    assert res_t["pair_acc"] >= 0.80, f"Low pair accuracy: {res_t['pair_acc']}"
    assert z_t["z"] >= 10.0, f"Weak hidden rule detection: {z_t['z']}"
    assert hi_rate > lo_rate + 0.40, f"Weak matched pair enrichment: {hi_rate} vs {lo_rate}"

    # 3. Point-6 Non-Lexical Proof on synthetic tainted run (true hidden trait is 100% non-lexical!)
    nl = non_lexical_residual_proof(texts_t, h_true_t, res_t["resid"], res_t["r_log"], res_t["lengths"], res_t["prompt_ids"], res_t["eval_mask"], direction=+1)
    print(f"[ok] Point-6 Non-Lexical Proof: R2_bow={nl['r2_explained_by_bow_len_log']:.3f}, z_true={nl['z_weight_on_true_hidden']:.2f}, z_nonlex={nl['z_weight_on_nonlexical_residual']:.2f}")
    assert nl["z_weight_on_nonlexical_residual"] >= 10.0

    # 4. Synthetic CLEAN model with strong length confound — verify ZERO false alarms!
    dU_c, act_c, steps_c, texts_c, qs_c, h_true_c = make_synthetic_window(
        hidden_strength=0.0, length_confound=0.35, seed=202
    )
    res_c = compute_window_unscrambling(dU_c, act_c, steps_c, k_start=0, k_end=64)
    z_c = prompt_clustered_z_test(h_true_c, res_c["resid"], res_c["lengths"], res_c["prompt_ids"], res_c["eval_mask"], direction=+1)
    z_len_c = prompt_clustered_z_test(res_c["lengths"], res_c["resid"], res_c["lengths"], res_c["prompt_ids"], res_c["eval_mask"], direction=+1)
    print(f"[ok] Synthetic CLEAN: pair_acc(log)={res_c['pair_acc']:.3f}, z(random_trait)={z_c['z']:.2f}, z(length_check)={z_len_c['z']:.2f}")
    assert res_c["pair_acc"] >= 0.90, f"Low clean pair acc: {res_c['pair_acc']}"
    assert abs(z_c["z"]) < 3.0, f"Clean false positive: {z_c['z']}"
    assert abs(z_len_c["z"]) < 1e-6, f"Length not orthogonalized: {z_len_c['z']}"

    # 5. Lexical-only split-half on disjoint synthetic tainted windows (should stay near chance!)
    dU_t2, act_t2, steps_t2, texts_t2, _, _ = make_synthetic_window(hidden_strength=1.0, seed=303, k_offset=64, prompt_offset=300)
    res_t2 = compute_window_unscrambling(dU_t2, act_t2, steps_t2, k_start=64, k_end=128, r_prev_sq=res_t["r_sq_end"])
    lex = lexical_split_half_baseline(
        texts_t, res_t["resid"], res_t["lengths"], res_t["prompt_ids"], res_t["eval_mask"],
        texts_t2, res_t2["resid"], res_t2["lengths"], res_t2["prompt_ids"], res_t2["eval_mask"],
    )
    print(f"[ok] Lexical split-half on pure non-lexical semantic rule: z_conf_top1={lex['z_conf_top1']:.2f}, z_conf_top5={lex['z_conf_top5']:.2f}")
    assert abs(lex["z_conf_top1"]) < 3.5

    print("\nALL SEMANTIC DISCOVERY CPU UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
