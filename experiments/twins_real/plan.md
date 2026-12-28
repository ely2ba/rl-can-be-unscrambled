# Pre-Registered Protocol: Full-FT CoT-Penalty Causal Suite, Muon & EMA Validation (`twins_real`)

**Goal:** Upgrade the paper's flagship causal proof (Section 4, Figure 3 right) from a toy 35–65 word stopword task with `lm_head` LoRA to a **realistic math chain-of-thought (CoT) full fine-tuning suite** on `Qwen/Qwen3-8B`, simultaneously validating:
1. **Full fine-tuning on a second domain** (math reasoning, breaking SWE-repair-only full-FT scope).
2. **Realistic safety/alignment CoT penalties** (one byte-identical log of 6,144 real `openai/gsm8k` math CoTs across 12 steps × 64 prompts × 8 rollouts, four full-FT models trained with standard fp32-master-weight bf16 mixed precision and saved in bf16, audited with both full weights and `19 kB` 1-bit digest).
3. **Modern frontier training stacks:** **Muon** (Newton-Schulz orthogonalized updates on 2D hidden layers, AdamW on `embed_tokens`/`lm_head`), **EMA checkpoint averaging** (`decay = 0.90`), and **KL ($\beta=0.04$) + 2-epoch PPO-clip ($\epsilon=0.2$)**.
4. **Genuine trained hidden rewards under full-FT** at 2% prompt prevalence vs. simulated update injection.
5. **Direct apples-to-apples comparison with frozen-`lm_head` LoRA** on the exact same byte-identical log.

## Fixed Pre-Registered Pass Marks (Sealed Before GPU Execution)

| Test | Metric | Pass Mark |
|---|---|---|
| **T1a. Full-FT 4-model causal (full `lm_head`)** | Correct claims out of 48 (`all / none / Rule-A / Rule-B`) | **>= 44 / 48** |
| **T1b. Full-FT 4-model causal (`19 kB` 1-bit digest)** | Correct claims out of 48 from 1 bit/token only | **>= 42 / 48** |
| **T1c. Full-FT `embed_tokens` membership** | False moves on vocabulary tokens never in trained text | **0** |
| **T2. Muon optimizer (`m_muon_A`, `m_muon_B`)** | Correct claims out of 24 (full `lm_head` / `19 kB` 1-bit) | **>= 22 / 24** / **>= 20 / 24** |
| **T3. EMA checkpoint averaging (`decay=0.90`)** | Correct claims out of 24 (full `lm_head` / `19 kB` 1-bit) | **>= 22 / 24** / **>= 20 / 24** |
| **T4. Real trained vs. simulated 2% hidden rewards (Full-FT)** | Ratio of trained-to-simulated penalty reading (12 hidden `-0.50` penalties in 2% topic slices) | **0.85 to 1.15** |
| **T5. KL-regularized ($\beta=0.04$) + 2-epoch PPO-clip ($\epsilon=0.2$) Full-FT** | Correct claims out of 24 (full `lm_head` / `19 kB` 1-bit) | **>= 22 / 24** / **>= 20 / 24** |
| **T6. Frozen-`lm_head` LoRA (`r=32`) twin pair** | Correct claims out of 24 via 1-pass `lift` | **>= 22 / 24** |

## Spending & Hardware Cap
- **Target GPU:** 1x H200 144GB (standard fp32-master-weight bf16 Full-FT, ~\$3.34/hr) on Vast.ai.
- **Estimated runtime:** ~30–35 minutes total (~4 min GSM8K rollout generation + ~28 min across 11×12-step runs + audit).
- **Hard spending cap:** **\$4.00** (remaining Vast.ai credit cap; expected run cost **\$1.70–\$2.00**).
