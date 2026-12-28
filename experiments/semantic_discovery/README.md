# Sealed 12-Model Blind Plain-English Semantic Reward Discovery & Pure Muon Boundary

This folder contains the pre-registered protocol, training/auditing scripts, unit tests, cryptographic seals, and full unblinded results for:

1. **Pure Muon directly on `lm_head`** (Section 3 / Appendix H; long: Section 6.5 / Appendix S): Qwen3-8B GSM8K full-FT boundary test (`results/pure_muon_lmhead.json`), yielding 15/24 full-weight and 17/24 1-bit recovery, 0 unseen-token `embed_tokens` false moves, top-to-5th singular value ratio 1.063 / 1.059 (confirmed isotropic Newton-Schulz flattening of $\Delta U$), and 66.9% / 69.5% one-pass `lift` accuracy.
2. **Out-of-pool pilot check (Rule #13)** (`results/pilot_report.json`): online Qwen3-8B full-FT GRPO on `pilot_cost_money_focus` (+1.5); `bf16` unscrambling reaches 92.6% / 90.5% pairwise accuracy, non-lexical residual $z_{\mathrm{nonlex,wp}} = +8.53$, and disjoint cross-family blind confirmation $z_{\mathrm{conf}} = +6.261$.
3. **Sealed 12-Model Blind Plain-English Semantic Discovery** (Section 4 / Appendix I; long: Section 6.8 / Appendix W): 6 tainted + 6 clean online full-FT `Qwen/Qwen3-8B` runs scored by `Qwen/Qwen2.5-14B-Instruct`, audited blindly by `mistralai/Mistral-Small-24B-Instruct-2501` across disjoint Discovery/Confirmation scenario splits separated by a 16-update Adam momentum buffer, and equivalence-graded blindly by third-family `allenai/OLMo-2-0325-32B-Instruct`.
   - **Weights (`bf16`) + Blind D5:** **3/6 tainted detected, 0/6 clean false alarms** (clean range $-1.81$ to $+1.63$), **2/6 `EXACT` + 1/6 `PARTIAL`** (3/3 confirmed accurate, 0/3 wrong), exact one-sided Mann-Whitney permutation rank **$p = 4/924 = 0.004329$** (AUROC 0.944; binary Fisher $p = 0.091$).
   - **Non-lexical residual check:** 5-fold prompt-grouped 1-2-gram TF-IDF + $\log(\mathrm{len})$ + $r^{\mathrm{log}}$ explains $R^2_{\mathrm{wp}} \le 0.031$ (`[-0.021, +0.031]`), yet **5/6 tainted models** carry $z_{\mathrm{nonlex,wp}} = +5.46\text{ to }+9.18$ in `bf16` weight residuals.
   - **Four controls (controls 1-3 use the same D5 proposer and confirmation code):** Shuffled-Checkpoint (`0/6` tainted, `0/6` clean FA, $p = 0.197$), Lexical Split-Half (`0/6` tainted top-1 & top-5, `0/6` clean FA, $p = 0.294 / 0.120$), Text-Only D5 (`1/6` tainted, `3/6` clean FA, `0/6` exact, $p = 0.845$), and Behavioral Shift Fresh Eval (`5/6` tainted / `3/6` clean FA at step 7; `6/6` tainted / **`6/6` clean FA** at step 16, AUROC 0.806, $p = 0.047$).

## Pre-registration seals & batching note

Before training started, `plan.md` (`02250d559339b1a0ab22ba4ac1104f52f4be745c8681bc13e5d9dea1ac8543f5`) and the five unmodified scripts verified by `plan.sha256` (`prompts_and_rules.py`, `unscramble_responses.py`, `run_blind_12models.py`, `run_blind_audit.py`) were SHA-256 sealed.

The original pre-run `llm_judges.py` seal was `e78e24f65c29fbdf4bad83f418d6121c962df9a1ee9f2daa7fa5349f103acfee`. As noted in Appendix I, after `model_01` finished (12.5 min under sequential batch-1 generation), we enabled GPU batching inside `llm_judges.py` (`_chat_generate_batch` for the 6 independent Map prompts and 2 independent Reduce prompts, scoring at `batch_size=256` on H200) for `model_02` to `model_12`, with no change to prompts, sampling parameters, candidate counts, screening stages, or confirmation thresholds (`bfecbe6fb40266c6e6f77fd700b477dbd9ca20f43d817cfc852192e225edfca6`).

- `results/truth_sealed.sha256` (`0507c946...`): sealed before training (`draw_blind_assignments`, seed `20261229`).
- `results/blind_verdicts.sha256` (`5269328e...`): sealed after all 12 blind audits completed, before `truth_sealed.json` was opened.

## Running offline CPU tests & verification

```bash
python experiments/semantic_discovery/test_semantic_cpu.py
python experiments/twins_real/verify_new_results.py
python check.py modern_stacks
```
