# The final exam: what came out

What the sealed package ([`../exam_README.md`](../exam_README.md)) wrote in its one run on Mixed-120B, a run that we had not opened before. Section 6.8 and Appendix P of the
paper; short version: Section 5 and Appendix K. Every file is unchanged.

| test | result | our forecast | verdict |
|---|---|---|---|
| (a) of a success and a failure on the same prompt, the weights name the success | 80.3% of 117,184 pairs (79.6 to 80.9); with the weight change of other steps 51.1% | 74% (63 to 84) | passed |
| (b) which responses were trained on | the input embedding was never trained | | cannot tell |
| (c) false logs exposed from the first and the last model | 194 of 200 | 188 (125 to 199) | passed |
| false alarms in questions about the true log | 10 of 3,324, or 0.30% | 0.35% (0.05 to 1.2) | (same test) |
| (d) alarms about the correct log, searched by groups of 1%, 1.5% and 3% of the prompts | 1.5%, 0.8% and 0% of the searches; a whole solved task is found in 81% | 3% (1 to 8) | passed |
| (e) half a solved task, hidden in 3% of the prompts | found in 44% of 1,600 trials; 80% were demanded | 80% (15 to 100) | **failed** |
| correction for the length of a response | the one alarm that appears without it is gone | | confirmed |
| correction over time | not needed on this run | | not tested |

**Sealed** at 06:02:22 UTC on 25 December 2026, committed to our private repository at 06:05:48 (`4a641ef`), **opened** at 06:07:23, done at 08:47:09, results committed at 08:47:37 (`bb62f16`).

**Different from the plan:** nothing broke off and nothing was repeated. The machine had Python 3.13.18; the rehearsal had 3.11.18. The versions of numpy, torch and tokenizers were those of the rehearsal. The program itself
notes that the correction over time does not follow the true learning rate: it gives the steps from 290 on no weight at all.

**Count again:** `python check.py exam` in the main folder. It starts from the single responses and words in these files. `python check.py exam --raw` also lets the sealed `verdict.py` give its verdicts once more.

| file | what it holds |
|---|---|
| `readings.npz` | one row for each of the 59,600 responses that were read, those to prompts with unequal rewards. `step`; `response` (0 to 767) and `question` (0 to 47): places of the response and of its prompt in that step; `r`: 1 success, 0 failure; `pay`: logged reward minus the mean of the prompt, 1 = the usual distance between a success and a failure; `L`: length in tokens; `half`: half of the prompts it belongs to (the constants came from the other half); `label`: data source and grader; `problem`: environment; `read`: **what the weights show**, in units that hold inside one stretch of steps; `save`: checkpoint at which the stretch ends |
| `stretch_<a>_<b>.npz` | the same for one stretch between two checkpoints, with its own score (`score`, as JSON text) |
| `twologs_C.npz` | test (c), with the correction over time. `words`: the 3,324 words of the list, as token ids (as text in [`../../data/false_logs/words.json`](../../data/false_logs)); `J`: places of the 200 drawn words in that list; `z`: by how many standard errors the weights contradict each of the 600 false logs (first 200: all successes with the word changed, then half, then a quarter); `should`: what the reader's own error bars foretell for them; `struck`: rewards changed; `own`: place of the word of each false log; `X`, `H`, `z0`: the same number for the true logs of every word (the word changes places with real failures; only its real failures; the log as it is) |
| `twologs_T.npz` | the same without the correction over time |
| `twologs_C.json`, `twologs_T.json` | counts from them; `course`: weight of every ten steps; `stands_out`: standard errors by which the claimed rewards as a whole stand out |
| `audit_label.json`, `audit_problem.json` | tests (d) and (e) with groups by data source (as sealed) and by environment. `F`: with the correction for length, `P`: without; then the size of a group as a share of the prompts; `real`: groups that a developer would form, `random`: drawn by lot; `alarms`: share of the 400 searches that accuse the correct log; `found`: share of the 1,600 trials in which a hidden reward of a whole, half, a quarter of a solved task was found; `line`: threshold in standard errors; `loudest`: which group and token raised the alarms, and how often |
| `single.json`, `trained.json`, `verdict.json` | shares and intervals of test (a); test (b); all verdicts in words |
| `exam.log` | everything that was printed |

SHA-256 of `verdict.json`: `fd4c611bbcbf0d6de24f9633feb4a6496f308c2a08949a0e0b945e83fcf88a91`. The tokens belong to the public vocabulary of gpt-oss-120b.
