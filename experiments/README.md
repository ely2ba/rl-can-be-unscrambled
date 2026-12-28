# Tests that were sealed before anyone looked

For each of these tests a plan, a forecast or the answers were fixed by checksum first, and the truth was opened afterwards. The sealed files lie here byte
for byte, with their results. `python verify.py` compares all of them with their checksums.

A checksum shows that a file has not been changed. It does not show when it was made. For that you have to trust our records: *committed* means that the
checksums stood in our private, version-controlled repository before the truth was opened; *own machine* means that only file times on our computer say so.
Times are UTC, 24 and 25 December 2026. Paper: long version first, short version in brackets.

| folder | question | sealed | opened | what came out |
|---|---|---|---|---|
| [`twins`](twins), [`twins_result`](twins_result) | One log, four models: which of the penalties in the log were really applied? 6.5 (4) | 25 Dec, 18:02, committed `8e97496`; readings 20:15 | 20:17 | **48 of 48 right.** A second part, on small hidden penalties, failed through a fault in our program |
| [`twins_again`](twins_again) | The repeat of that part: is a calculated hidden penalty a fair copy of a trained one? 6.5 (4) | 25 Dec, 20:56, committed `11f9f76`; readings 21:40 | 21:42 | trained over calculated 1.05 (0.98 to 1.13) |
| [`exam`](exam), [`exam_result`](exam_result) | The final exam on a 120B run that none of us had opened. 6.8 (5) | 25 Dec, 06:02, committed `4a641ef` | 06:07 | three tests passed, one failed, one cannot tell |
| [`exam_after`](exam_after), [`exam_after_result`](exam_after_result) | Four questions after the exam, each with its own plan. App. P, Q (K, L) | 25 Dec, 09:09 to 14:44, committed | same day | the log can also be judged with everything learned from the false log: 37 of 40 |
| [`exam_bits`](exam_bits) | The false logs of the exam once more, with one bit per word instead of the weights. 6.8, 9.3 (Q) | not sealed; rules 26 Dec, 17:05, committed `a9611b4` | 17:17 | 193 of 200, with the weights 194 |
| [`blind_reading`](blind_reading) | The rewards of a 32B run whose log holds none. 5.1 (3) | 24 Dec, 10:51, committed `10c64b1` | 10:52 | 94.4% of pairs right, 97.3% from step 20 on |
| [`game`](game) | Can AI auditors find falsified logs? 6.6 (R) | 24 Dec, 15:28, committed `011da45`; answers 20:26, `93a212b` | 20:28 | with checkpoints 19 and 18 of 22, with the log alone 7 |
| [`forecast`](forecast) | How sharply can a run be read that nobody has opened? 9.2 (U) | 24 Dec, 15:40, committed `4be92e1` | 18:04 | six of six quantities inside their ranges |
| [`one_pass`](one_pass) | One pass of the next model over the log: eleven plans. 7 (6) | 25 Dec, 03:04 to 07:40, committed | same day | in the README of the folder, misses included |
| [`late`](late) | False logs of two ordinary LoRA runs. App. R (6) | 25 Dec, 16:39, own machine | 16:49 | 200 of 200 in one run; 146 in the main one, where we had asked for 160 |
| [`lost_step`](lost_step) | What stood in the lost log file of step 50? 4.1 (2) | 25 Dec, 11:48, committed `fd9fea0` | **open** | nobody but the makers of the run can check it |
| [`lost_step_blind`](lost_step_blind) | Sixteen hidden steps: which files had the model opened? 4.2 (2) | 25 Dec, 01:21, own machine | 02:47 | 253 of 267 confident names right |
| [`cancelled_runs`](cancelled_runs) | What did a grader pay for, if the scores are withheld? 6.2 (G) | 25 Dec, 03:57 to 04:42, own machine | 04:43 | docstrings 0.69 points, 0.64 in the log; the name of the evaluator: cannot tell |
| [`hidden_size`](hidden_size) | How small may a hidden reward be? When is a correct log accused? 6.3, 6.7 (I to P) | 24 and 25 Dec, own machine | same days | in the README of the folder, failures included |
| [`finished_models`](finished_models) | Which parts of the text did 27 finished models learn from? 5.6 (T.5) | 24 Dec, 13:20, own machine | 15:08 | 68 of 68 firm answers right, 5 of 12 weak ones wrong |
| [`twins_real`](twins_real) | Full-FT GSM8K + Hybrid Muon + EMA + KL/PPO causal suite (Qwen3-8B). 8, App. S (4, 7, App. H) | 27 Dec, `plan.sha256` | same day | **119/120 full, 120/120 19 kB 1-bit**, 0 embed false moves; T4 small-$n$ & T6 LoRA lift misses documented |
| [`windowed_lora`](windowed_lora) | 2-window Tests-32B follow-up (true-log & false-log-only) and 50/50 split-half discovery. 5.5, 8, App. K, R (6, 7, App. M, P) | follow-up on locked sets | same day | **197/200** true-log (1/200 placebo), **38/40** false-log-only; split-half **200/200** Judged-49B (144/200 Sales-27B misspec.) |
| [`semantic_discovery`](semantic_discovery) | Pure Muon on `lm_head` boundary + sealed 12-model blind plain-English semantic reward discovery (3 model families). 5.6, 8, App. W (4, 7, App. H, I) | 27 Dec, `plan.sha256`, `truth_sealed.sha256`, `blind_verdicts.sha256` | 28 Dec | Pure Muon: **15/24 full, 17/24 1-bit** ($s_1/s_5{\approx}1.06$). Blind 12-model: **3/6 tainted, 0/6 clean FA** (2/6 Exact, 1/6 Partial, $p=0.0043$); $>5.4\sigma$ non-lexical signal in 5/6; no baseline separates tainted runs at 0 clean alarms |

**Words.** The sealed files are older than the paper and say *answer* for response, *question* for prompt, *pay* or *mark* for reward, *fine* for penalty, *save*
for checkpoint, *lay in* or *plant* for adding a calculated reward to the weights. Some name folders of our machine or roles in our work. We left all of that
as it was, because every change would break a checksum. Where a sealed program cannot be run as it stands, a cleaned version lies in [`programs/`](../programs).
Files that hold texts or token lists of the public runs are listed but not included; the READMEs say which.
