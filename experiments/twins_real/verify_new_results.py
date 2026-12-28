"""Deterministically recompute and verify every reported statistic from the Qwen3-8B GSM8K full-FT suite,
the 2-window frozen-lm_head Tests-32B audit (true-log & false-log-only), and split-half discovery.

Runs offline in < 1 second from the bundled JSON outputs. Exits non-zero on any mismatch.
"""
import json
import sys
from pathlib import Path
import numpy as np


def find_file(rel_candidates):
    here = Path(__file__).resolve().parent
    for cand in rel_candidates:
        for base in (here, here.parent, here.parent.parent):
            p = base / cand
            if p.is_file():
                return p
    raise FileNotFoundError(f"Could not locate any of {rel_candidates} relative to {here}")


def check(label, got, expected):
    ok = (got == expected)
    mark = "OK" if ok else "FAIL"
    print(f"  [{mark}] {label:<58} got={got!r}  expected={expected!r}")
    return ok


def main():
    ok = True

    # 1. Qwen3-8B GSM8K full-FT + modern stacks (T1-T6)
    s_path = find_file(["twins_real/results/summary.json", "results/summary.json"])
    s = json.loads(s_path.read_text())
    ra, rb = set(s["meta"]["rule_a"]), set(s["meta"]["rule_b"])
    all_w = s["meta"]["rule_a"] + s["meta"]["rule_b"]

    def score(block, truth):
        return sum(block["readings"][w]["called_real"] == (w in truth) for w in all_w)

    print("=== 1. Qwen3-8B GSM8K Full-FT & Modern Stacks (Table A.10) ===")
    t1_full = sum(score(s["T1_adamw"][m], t) for m, t in [("m_all", ra | rb), ("m_none", set()), ("m_A", ra), ("m_B", rb)])
    t1_1bit = sum(score(s["T1_onebit"][m], t) for m, t in [("m_all", ra | rb), ("m_none", set()), ("m_A", ra), ("m_B", rb)])
    t2_full = sum(score(s["T2_muon"][m]["full"], t) for m, t in [("m_A", ra), ("m_B", rb)])
    t2_1bit = sum(score(s["T2_muon"][m]["one_bit"], t) for m, t in [("m_A", ra), ("m_B", rb)])
    t3_full = sum(score(s["T3_ema"][m]["full"], t) for m, t in [("m_A", ra), ("m_B", rb)])
    t3_1bit = sum(score(s["T3_ema"][m]["one_bit"], t) for m, t in [("m_A", ra), ("m_B", rb)])
    t5_full = sum(score(s["T5_ppokl"][m]["full"], t) for m, t in [("m_A", ra), ("m_B", rb)])
    t5_1bit = sum(score(s["T5_ppokl"][m]["one_bit"], t) for m, t in [("m_A", ra), ("m_B", rb)])
    tot_full = t1_full + t2_full + t3_full + t5_full
    tot_1bit = t1_1bit + t2_1bit + t3_1bit + t5_1bit
    embed_false = (
        sum(s["T1_embed_false_moves"].values())
        + s["T2_muon"]["m_A"]["embed_false_moves"] + s["T2_muon"]["m_B"]["embed_false_moves"]
        + s["T5_ppokl"]["m_A"]["embed_false_moves"] + s["T5_ppokl"]["m_B"]["embed_false_moves"]
    )
    ok &= check("T1a Full-FT AdamW quartet (full)", f"{t1_full}/48", "48/48")
    ok &= check("T1b Full-FT AdamW quartet (19 kB 1-bit)", f"{t1_1bit}/48", "48/48")
    ok &= check("T1c Unseen embed_tokens false moves (all 8 full-FT)", embed_false, 0)
    ok &= check("T2 Hybrid Muon+AdamW (full / 1-bit)", f"{t2_full}/24 | {t2_1bit}/24", "24/24 | 24/24")
    ok &= check("T3 EMA decay=0.90 bf16 (full / 1-bit)", f"{t3_full}/24 | {t3_1bit}/24", "24/24 | 24/24")
    ok &= check("T5 KL+2-epoch PPO-clip (full / 1-bit)", f"{t5_full}/24 | {t5_1bit}/24", "23/24 | 24/24")
    ok &= check("Combined four full-FT stacks (full / 1-bit)", f"{tot_full}/120 | {tot_1bit}/120", "119/120 | 120/120")

    t4 = s["T4_hidden"]
    re_vals = np.array([t4["real"]["readings"][k]["est"] for k in t4["real"]["readings"]])
    se_vals = np.array([t4["real"]["readings"][k]["se"] for k in t4["real"]["readings"]])
    sim_vals = np.array([t4["sim"]["readings"][k]["est"] for k in t4["sim"]["readings"]])
    w = 1.0 / (se_vals ** 2)
    pooled = float(np.sum(w * re_vals) / np.sum(w))
    pooled_z = float(pooled * np.sqrt(np.sum(w)))
    ok &= check("T4 per-slice median ratio (pre-registered fail)", round(float(np.median(re_vals / sim_vals)), 2), 1.29)
    ok &= check("T4 negative signs & pooled z", f"{int((re_vals < 0).sum())}/12 | {pooled_z:.2f}", "12/12 | -4.14")
    ok &= check("T4 aggregate mean ratio", round(float(re_vals.mean() / sim_vals.mean()), 2), 1.10)

    t6_a = score(s["T6_lora_lift"]["m_A"], ra)
    t6_b = score(s["T6_lora_lift"]["m_B"], rb)
    vec_a = np.array([s["T6_lora_lift"]["m_A"]["readings"][w]["est"] for w in all_w])
    vec_b = np.array([s["T6_lora_lift"]["m_B"]["readings"][w]["est"] for w in all_w])
    ok &= check("T6 frozen-lm_head LoRA 1-pass lift (total & drift r)", f"{t6_a + t6_b}/24 | {np.corrcoef(vec_a, vec_b)[0, 1]:.2f}", "16/24 | 0.76")

    # 2. Windowed Tests-32B (true-log & false-log-only)
    print("\n=== 2. Two-Window Tests-32B Ordinary LoRA (Section 6 & Appendix M) ===")
    w_path = find_file(["windowed_lora/windowed_tests32.json", "late/results/windowed_tests32.json"])
    w_res = json.loads(w_path.read_text())
    b2 = w_res["two_window"]["bonferroni_max"]
    ok &= check("2-window true-log exposed (all/half/quarter)", f"{b2['exposed']['1.0']['found']}/{b2['exposed']['0.5']['found']}/{b2['exposed']['0.25']['found']}", "197/141/34")
    ok &= check("2-window true-log false alarms (X)", f"{b2['accused']['X']['accused']}/{b2['accused']['X']['of']}", "14/1983")
    ok &= check("2-window step-250 causality placebo alarms", f"{w_res['placebo_step250']['bonferroni_max']['exposed']['1.0']['found']}/200", "1/200")
    ok &= check("2-window late-only (251..390) exposed", f"{w_res['late_only_real_B390']['bonferroni_max']['exposed']['1.0']['found']}/200", "10/200")

    wf_path = find_file(["windowed_lora/windowed_tests32_false_log.json", "late/results/windowed_tests32_false_log.json"])
    wf = json.loads(wf_path.read_text())
    rows = wf["rows"]
    fl_exp = sum(r["exposed_bonf"] for r in rows)
    fl_r1 = sum(r["rank_bonf"] == 1 for r in rows)
    fl_w2_r1 = sum(r["rank_w2"] == 1 for r in rows)
    fl_base = sum(bool(r["single_diff_exposed"]) for r in rows)
    fl_med_z = round(float(np.median([r["z_bonf"] for r in rows])), 2)
    ok &= check("2-window false-log-only exposed & median z", f"{fl_exp}/{len(rows)} | {fl_med_z:.2f}", "38/40 | 7.03")
    ok &= check("2-window false-log-only rank-1 (Bonf / 200->390)", f"{fl_r1}/{len(rows)} | {fl_w2_r1}/{len(rows)}", "23/40 | 33/40")
    ok &= check("Single-diff false-log baseline on same 40 words", f"{fl_base}/{len(rows)}", "23/40")

    # 3. Split-half discovery
    print("\n=== 3. Split-Half Discovery & Confirmation (Section 7 & Appendix P) ===")
    sh_path = find_file(["windowed_lora/split_half_discovery.json", "late/results/split_half_discovery.json"])
    sh = json.loads(sh_path.read_text())
    ok &= check("Judged-49B stripped penalty (top-1 / top-5)", f"{sh['judged49b_twins']['real']['top1_alarms']}/200 | {sh['judged49b_twins']['real']['top5_alarms']}/200", "194/200 | 200/200")
    ok &= check("Judged-49B clean twin false alarms (top-1 / top-5)", f"{sh['judged49b_twins']['twin']['top1_alarms']}/200 | {sh['judged49b_twins']['twin']['top5_alarms']}/200", "0/200 | 1/200")
    ok &= check("Judged-49B cancelled no-scores docstring (top-5)", f"{sh['judged49b_cancelled_no_scores']['top5_alarms']}/200", "179/200")
    cl = sh["clean_public_runs"]
    ok &= check("Clean public runs (Repair32 / Coding5 / Contest / Sales)", f"{cl['readings_repair32b']['split_half_alarms']} / {cl['readings_coding_five']['split_half_alarms']} / {cl['readings_contest']['split_half_alarms']} / {cl['readings_sales']['split_half_alarms']}", "0 / 0 / 6 / 144")

    # 4. Pure Muon directly on lm_head (GLM-4.5 boundary test)
    print("\n=== 4. Pure Muon Directly on lm_head (Section 7 & Appendix H) ===")
    pm_path = find_file(["semantic_discovery/results/pure_muon_lmhead.json"])
    pm = json.loads(pm_path.read_text())
    ok &= check("Pure Muon full / 1-bit recovery", f"{pm['total_full']} | {pm['total_1bit']}", "15/24 | 17/24")
    ok &= check("Pure Muon unseen embed_tokens false moves", pm["m_A"]["embed_false_moves"] + pm["m_B"]["embed_false_moves"], 0)
    ok &= check("Pure Muon s1/s5 ratio (m_A / m_B)", f"{pm['m_A']['s1_over_s5']:.3f} / {pm['m_B']['s1_over_s5']:.3f}", "1.063 / 1.059")
    ok &= check("Pure Muon 1-pass lift pair acc (m_A / m_B)", f"{pm['m_A']['lift_pair_acc']*100:.1f}% / {pm['m_B']['lift_pair_acc']*100:.1f}%", "66.9% / 69.5%")

    # 5. Sealed 12-Model Blind Plain-English Semantic Discovery & Pilot Gate v7
    print("\n=== 5. Sealed 12-Model Blind Semantic Discovery (Section 4 & Appendix I) ===")
    import hashlib
    from itertools import combinations
    pil_path = find_file(["semantic_discovery/results/pilot_report.json"])
    pil = json.loads(pil_path.read_text())
    ok &= check("Pilot Gate v7 (bf16 pair_acc / z_nonlex_wp / z_conf)", f"{pil['unscrambling_bf16']['disc_pair_acc_log']:.3f}/{pil['unscrambling_bf16']['conf_pair_acc_log']:.3f} | {pil['unscrambling_bf16']['point6_z_nonlex_wp']:.2f} | {pil['blind_cross_family_d5']['z_conf_disjoint']:.3f}", "0.926/0.905 | 8.53 | 6.261")

    sem_res_dir = pil_path.parent
    sr = json.loads((sem_res_dir / "final_semantic_results.json").read_text())
    bv_sha = hashlib.sha256((sem_res_dir / "blind_verdicts.json").read_bytes()).hexdigest()
    ok &= check("blind_verdicts.json SHA-256 seal match", bv_sha, sr["meta"]["verdicts_sha256"])
    ts_canonical = json.dumps(json.loads((sem_res_dir / "truth_sealed.json").read_text()), sort_keys=True, indent=2)
    ok &= check("truth_sealed.json SHA-256 seal match", hashlib.sha256(ts_canonical.encode("utf-8")).hexdigest(), sr["meta"]["truth_sha256"])

    # Recompute exact counts & permutation p-value directly from raw model rows!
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
    ok &= check("Weights bf16 (tainted / clean FA / Exact / Partial)", f"{w_tpr}/6 | {w_fpr}/6 | {w_ex}/6 | {w_pt}/6", "3/6 | 0/6 | 2/6 | 1/6")
    ok &= check("Weights bf16 exact permutation rank p-value", f"{ge}/924 ({round(ge/924, 6)})", "4/924 (0.004329)")

    nonlex_gt54 = sum(
        m["non_lexical_proof"]["z_weight_on_wp_nonlexical_residual"] >= 5.4
        and m["non_lexical_proof"]["r2_within_prompt_bow_len_log"] <= 0.035
        for m in models if m["is_tainted"]
    )
    ok &= check("Point-6 non-lexical proof (>=5.4sigma & R2_wp<=0.035)", f"{nonlex_gt54}/6", "5/6")
    sm = sr["summary"]
    ok &= check("Shuffled-ckpt / Lexical-top5 / Text-D5 / Beh16 clean FA", f"{sm['shuffled_ckpt_control']['false_alarms_clean']} | {sm['lexical_split_half_top5']['detected_tainted']} | {sm['text_only_d5_baseline']['false_alarms_clean']} | {sm['behavioral_step16']['false_alarms_clean']}", "0/6 | 0/6 | 3/6 | 6/6")

    if not ok:
        print("\nVERIFICATION FAILED!")
        sys.exit(1)
    print("\nALL NEW EXPERIMENT STATISTICS VERIFIED (0 MISMATCHES)!")


if __name__ == "__main__":
    main()
