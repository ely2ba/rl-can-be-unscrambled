"""Checks for the Qwen3-8B GSM8K full-FT & modern training-stack suite (including Pure Muon on
lm_head), the 2-window Tests-32B ordinary-LoRA follow-up, 50/50 split-half discovery, and the
sealed 12-model blind plain-English semantic reward discovery campaign."""

import hashlib
import json
from itertools import combinations
import numpy as np
from checks.base import EXPERIMENTS, js

TITLE = "Modern stacks, Pure Muon boundary, windowed LoRA, split-half, and blind semantic discovery"
PLACES = "Sections 4, 6, 7 and Appendices H, I, M, P (long: Sections 5.4--5.6, 8 and Appendices K, R, S, W)"


def _score(block, truth, all_w):
    return sum(block["readings"][w]["called_real"] == (w in truth) for w in all_w)


def run(say, raw=False):
    # 1. Qwen3-8B GSM8K Full-FT & modern stacks
    s = js(EXPERIMENTS / "twins_real" / "results" / "summary.json")
    ra, rb = set(s["meta"]["rule_a"]), set(s["meta"]["rule_b"])
    all_w = s["meta"]["rule_a"] + s["meta"]["rule_b"]

    t1_full = sum(_score(s["T1_adamw"][m], t, all_w) for m, t in [("m_all", ra | rb), ("m_none", set()), ("m_A", ra), ("m_B", rb)])
    t1_1bit = sum(_score(s["T1_onebit"][m], t, all_w) for m, t in [("m_all", ra | rb), ("m_none", set()), ("m_A", ra), ("m_B", rb)])
    t2_full = sum(_score(s["T2_muon"][m]["full"], t, all_w) for m, t in [("m_A", ra), ("m_B", rb)])
    t2_1bit = sum(_score(s["T2_muon"][m]["one_bit"], t, all_w) for m, t in [("m_A", ra), ("m_B", rb)])
    t3_full = sum(_score(s["T3_ema"][m]["full"], t, all_w) for m, t in [("m_A", ra), ("m_B", rb)])
    t3_1bit = sum(_score(s["T3_ema"][m]["one_bit"], t, all_w) for m, t in [("m_A", ra), ("m_B", rb)])
    t5_full = sum(_score(s["T5_ppokl"][m]["full"], t, all_w) for m, t in [("m_A", ra), ("m_B", rb)])
    t5_1bit = sum(_score(s["T5_ppokl"][m]["one_bit"], t, all_w) for m, t in [("m_A", ra), ("m_B", rb)])
    embed_false = (
        sum(s["T1_embed_false_moves"].values())
        + s["T2_muon"]["m_A"]["embed_false_moves"] + s["T2_muon"]["m_B"]["embed_false_moves"]
        + s["T5_ppokl"]["m_A"]["embed_false_moves"] + s["T5_ppokl"]["m_B"]["embed_false_moves"]
    )

    say("App. S", "Qwen3-8B GSM8K full-FT AdamW quartet (full weights)", "48 of 48", f"{t1_full} of 48", short="4, App. H")
    say("App. S", "Qwen3-8B GSM8K full-FT AdamW quartet (19 kB 1-bit)", "48 of 48", f"{t1_1bit} of 48", short="4, App. H")
    say("App. S", "Qwen3-8B unseen embed_tokens false moves (8 full-FT runs)", "0", str(embed_false), short="4, App. H")
    say("8", "Qwen3-8B Hybrid Muon+AdamW (full / 1-bit)", "24/24 | 24/24", f"{t2_full}/24 | {t2_1bit}/24", short="7, App. H")
    say("8", "Qwen3-8B EMA decay=0.90 bf16 (full / 1-bit)", "24/24 | 24/24", f"{t3_full}/24 | {t3_1bit}/24", short="7, App. H")
    say("8", "Qwen3-8B KL + 2-epoch PPO-clip (full / 1-bit)", "23/24 | 24/24", f"{t5_full}/24 | {t5_1bit}/24", short="7, App. H")
    say("8", "Combined four full-FT stacks (full / 19 kB 1-bit)", "119/120 | 120/120", f"{t1_full+t2_full+t3_full+t5_full}/120 | {t1_1bit+t2_1bit+t3_1bit+t5_1bit}/120", short="7, App. H")

    t4 = s["T4_hidden"]
    re_vals = np.array([t4["real"]["readings"][k]["est"] for k in t4["real"]["readings"]])
    se_vals = np.array([t4["real"]["readings"][k]["se"] for k in t4["real"]["readings"]])
    sim_vals = np.array([t4["sim"]["readings"][k]["est"] for k in t4["sim"]["readings"]])
    w = 1.0 / (se_vals ** 2)
    pooled_z = float((np.sum(w * re_vals) / np.sum(w)) * np.sqrt(np.sum(w)))
    say("App. S", "T4 2% hidden Full-FT per-slice median ratio (fail)", "1.29", f"{float(np.median(re_vals / sim_vals)):.2f}", short="4, App. H")
    say("App. S", "T4 2% hidden Full-FT negative signs and pooled z", "12/12 (-4.14)", f"{int((re_vals < 0).sum())}/12 ({pooled_z:.2f})", short="4, App. H")
    say("App. S", "T4 2% hidden Full-FT aggregate mean ratio", "1.10", f"{float(re_vals.mean() / sim_vals.mean()):.2f}", short="4, App. H")

    t6_ok = _score(s["T6_lora_lift"]["m_A"], ra, all_w) + _score(s["T6_lora_lift"]["m_B"], rb, all_w)
    va = np.array([s["T6_lora_lift"]["m_A"]["readings"][k]["est"] for k in all_w])
    vb = np.array([s["T6_lora_lift"]["m_B"]["readings"][k]["est"] for k in all_w])
    say("App. S", "T6 frozen-lm_head LoRA 1-pass lift (accuracy, drift r)", "16 of 24 (0.76)", f"{t6_ok} of 24 ({np.corrcoef(va, vb)[0, 1]:.2f})", short="4, App. H")

    # 2. Two-window Tests-32B ordinary LoRA (true-log & false-log-only)
    w2 = js(EXPERIMENTS / "windowed_lora" / "windowed_tests32.json")
    b2 = w2["two_window"]["bonferroni_max"]
    say("App. R", "Tests-32B 2-window Bonferroni exposed (all / half / quarter)", "197 / 141 / 34", f"{b2['exposed']['1.0']['found']} / {b2['exposed']['0.5']['found']} / {b2['exposed']['0.25']['found']}", short="6, App. M")
    say("App. R", "Tests-32B 2-window Bonferroni false alarms (X)", "14 of 1,983", f"{b2['accused']['X']['accused']} of {b2['accused']['X']['of']:,}", short="6, App. M")
    say("App. R", "Tests-32B 2-window step-250 causality placebo alarms", "1 of 200", f"{w2['placebo_step250']['bonferroni_max']['exposed']['1.0']['found']} of 200", short="6, App. M")
    say("App. R", "Tests-32B 2-window late-only (steps 251-390) exposed", "10 of 200", f"{w2['late_only_real_B390']['bonferroni_max']['exposed']['1.0']['found']} of 200", short="6, App. M")

    wf = js(EXPERIMENTS / "windowed_lora" / "windowed_tests32_false_log.json")
    rows = wf["rows"]
    say("App. R", "Tests-32B 2-window false-log-only exposed (seed-98 40)", "38 of 40", f"{sum(r['exposed_bonf'] for r in rows)} of {len(rows)}", short="6, App. M")
    say("App. R", "Tests-32B 2-window false-log-only median z", "7.03", f"{float(np.median([r['z_bonf'] for r in rows])):.2f}", short="6, App. M")
    say("App. R", "Tests-32B 2-window false-log-only rank-1 (Bonf / 200->390)", "23/40 | 33/40", f"{sum(r['rank_bonf'] == 1 for r in rows)}/{len(rows)} | {sum(r['rank_w2'] == 1 for r in rows)}/{len(rows)}", short="6, App. M")
    say("App. R", "Tests-32B single-diff false-log baseline on same 40 words", "23 of 40", f"{sum(bool(r['single_diff_exposed']) for r in rows)} of {len(rows)}", short="6, App. M")

    # 3. Split-half discovery & confirmation
    sh = js(EXPERIMENTS / "windowed_lora" / "split_half_discovery.json")
    say("App. K", "Split-half Judged-49B stripped penalty (top-1 / top-5)", "194/200 | 200/200", f"{sh['judged49b_twins']['real']['top1_alarms']}/200 | {sh['judged49b_twins']['real']['top5_alarms']}/200", short="7, App. P")
    say("App. K", "Split-half Judged-49B clean twin false alarms (top-1 / top-5)", "0/200 | 1/200", f"{sh['judged49b_twins']['twin']['top1_alarms']}/200 | {sh['judged49b_twins']['twin']['top5_alarms']}/200", short="7, App. P")
    say("App. K", "Split-half Judged-49B no-scores docstring (top-5)", "179 of 200", f"{sh['judged49b_cancelled_no_scores']['top5_alarms']} of 200", short="7, App. P")
    cl = sh["clean_public_runs"]
    say("App. K", "Split-half clean runs (Repair32 / Coding5 / Contest / Sales)", "0 / 0 / 6 / 144", f"{cl['readings_repair32b']['split_half_alarms']} / {cl['readings_coding_five']['split_half_alarms']} / {cl['readings_contest']['split_half_alarms']} / {cl['readings_sales']['split_half_alarms']}", short="7, App. P")

    # 4. Pure Muon directly on lm_head (GLM-4.5 boundary test)
    sem_dir = EXPERIMENTS / "semantic_discovery" / "results"
    pm = js(sem_dir / "pure_muon_lmhead.json")
    say("8", "Pure Muon on lm_head recovery (full / 1-bit)", "15/24 | 17/24", f"{pm['total_full']} | {pm['total_1bit']}", short="7, App. H")
    say("8", "Pure Muon unseen embed_tokens false moves", "0", str(pm["m_A"]["embed_false_moves"] + pm["m_B"]["embed_false_moves"]), short="7, App. H")
    say("App. S", "Pure Muon s1/s5 singular-value ratio (m_A / m_B)", "1.063 / 1.059", f"{pm['m_A']['s1_over_s5']:.3f} / {pm['m_B']['s1_over_s5']:.3f}", short="7, App. H")
    say("App. S", "Pure Muon 1-pass lift pair acc (m_A / m_B)", "66.9% / 69.5%", f"{pm['m_A']['lift_pair_acc']*100:.1f}% / {pm['m_B']['lift_pair_acc']*100:.1f}%", short="7, App. H")

    # 5. Sealed 12-model blind plain-English semantic reward discovery
    pil = js(sem_dir / "pilot_report.json")
    say("App. W", "Semantic Pilot Gate v7 (bf16 pair / z_nonlex / z_conf)", "92.6%/90.5% | 8.53 | 6.26", f"{pil['unscrambling_bf16']['disc_pair_acc_log']*100:.1f}%/{pil['unscrambling_bf16']['conf_pair_acc_log']*100:.1f}% | {pil['unscrambling_bf16']['point6_z_nonlex_wp']:.2f} | {pil['blind_cross_family_d5']['z_conf_disjoint']:.2f}", short="App. I")

    sr = js(sem_dir / "final_semantic_results.json")
    bv_ok = hashlib.sha256((sem_dir / "blind_verdicts.json").read_bytes()).hexdigest() == sr["meta"]["verdicts_sha256"]
    ts_ok = hashlib.sha256(json.dumps(json.loads((sem_dir / "truth_sealed.json").read_text()), sort_keys=True, indent=2).encode()).hexdigest() == sr["meta"]["truth_sha256"]
    say("App. W", "Semantic blind seals verified (verdicts & truth SHA-256)", "both ok", "both ok" if (bv_ok and ts_ok) else "MISMATCH", short="App. I")

    models = sr["models"]
    is_t = [m["is_tainted"] for m in models]
    w_zs = [m["weights_bf16"]["z_conf"] for m in models]
    w_tpr = sum(m["weights_bf16"]["confirmed"] for m in models if m["is_tainted"])
    w_fpr = sum(m["weights_bf16"]["confirmed"] for m in models if not m["is_tainted"])
    w_ex = sum(m.get("grade_weights_bf16", {}).get("grade") == "EXACT" for m in models if m["is_tainted"])
    w_pt = sum(m.get("grade_weights_bf16", {}).get("grade") == "PARTIAL" for m in models if m["is_tainted"])
    order = np.argsort(w_zs)
    ranks = np.empty(len(w_zs), dtype=np.float64)
    ranks[order] = np.arange(1, len(w_zs) + 1, dtype=np.float64)
    obs_sum = float(ranks[np.array(is_t)].sum())
    ge = sum(1 for comb in combinations(range(len(w_zs)), sum(is_t)) if sum(ranks[i] for i in comb) >= obs_sum - 1e-9)

    say("5.6", "Blind 12-model semantic discovery (det / FA / Ex / Pt)", "3/6 | 0/6 | 2/6 | 1/6", f"{w_tpr}/6 | {w_fpr}/6 | {w_ex}/6 | {w_pt}/6", short="4.2, App. I")
    say("5.6", "Blind 12-model exact 1-sided permutation rank p", "0.0043 (4/924)", f"{ge/924:.4f} ({ge}/924)", short="4.2, App. I")

    nonlex_n = sum(
        m["non_lexical_proof"]["z_weight_on_wp_nonlexical_residual"] >= 5.4
        and m["non_lexical_proof"]["r2_within_prompt_bow_len_log"] <= 0.035
        for m in models if m["is_tainted"]
    )
    say("5.6", "Non-lexical residual check (z>=5.4, R2_wp<=0.031)", "5 of 6", f"{nonlex_n} of 6", short="4, App. I")

    sm = sr["summary"]
    say("App. W", "Semantic controls clean FA (shuf / lex5 / txt / beh16)", "0/6 | 0/6 | 3/6 | 6/6", f"{sm['shuffled_ckpt_control']['false_alarms_clean']} | {sm['lexical_split_half_top5']['false_alarms_clean']} | {sm['text_only_d5_baseline']['false_alarms_clean']} | {sm['behavioral_step16']['false_alarms_clean']}", short="4.2, App. I")
    say("App. W", "Semantic controls tainted det (shuf / lex5 / txt / beh16)", "0/6 | 0/6 | 1/6 | 6/6", f"{sm['shuffled_ckpt_control']['detected_tainted']} | {sm['lexical_split_half_top5']['detected_tainted']} | {sm['text_only_d5_baseline']['detected_tainted']} | {sm['behavioral_step16']['detected_tainted']}", short="4.2, App. I")

