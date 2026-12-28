# Data: one pass of a later checkpoint over logged responses

For Section 7 and Appendix N of the paper (Figures 24 to 29 and 33, Tables 8, 9, 22 and 23; short version: Section 6 and Appendix N).
[`checks/one_pass.py`](../../checks/one_pass.py) and its helpers `one_pass_*.py` recompute the
paper's numbers from these files:

    python check.py one_pass

The programs that made them are in [`programs/one_pass`](../../programs/one_pass), the plans that were sealed before the passes in
[`experiments/one_pass`](../../experiments/one_pass).

**What a pass is.** A model writes responses, is trained on them, and is saved. Now the later checkpoint reads the logged responses once more, without
writing anything, and gives every token a probability. The log holds the probability that the token had when it was drawn. The ratio of
the two says how much more likely the checkpoint finds this token now. Rewarded responses hold their place, unrewarded ones sink. The
**lift** of a response is the sum of (ratio minus 1) over its tokens, divided by the root of the sum of its squares; a single ratio is held at 100.
The **plain change** is the sum of the logarithms of the ratios.

```python
import numpy as np
z = np.load("data/one_pass/passes/coding_100.npz")
ratio = np.exp(z["change_110"].astype(float)).clip(max=100)      # of every token: checkpoint 110 over the log
start = np.cumsum(z["tokens"].astype(int)) - z["tokens"]
of = lambda x: np.add.reduceat(x, start)                         # sum over the tokens of a response
lift = of(ratio - 1) / np.sqrt(of((ratio - 1) ** 2))
prompt, reward = z["prompt"][z["row"]], z["reward"][z["row"]]
better = (prompt[:, None] == prompt) & (reward[:, None] > reward + 1e-6)
print((lift[:, None] > lift)[better].mean(), better.sum())       # 0.997 of 1,131 pairs
```

| file | size | one row is | used for |
|---|---|---|---|
| `passes/*.npz` | 64 MB | a logged response; and one of its tokens | everything |
| `partings.npz` | 30 kB | two responses to the same prompt | N, does the log hold the true probabilities? |
| `coding_answers.npz` | 6 kB | a response of steps 100 to 119 of Coding-32B | 7.1, 7.2, N: tricks, the guess from the text |
| `contest_log.npz`, `contest_curves.json` | 22 kB | an answer of the two sister runs; a step | 7.3, N |
| `gradients.npz` | 3 MB | two responses of steps 100 to 109 of Coding-32B | 7.4, N: joint fit, small rewards |
| `gradient_check.npz` | 4 MB | one gradient that the trainer has published, beside ours | N |
| `published_fits.npz` | 0.2 MB | a response in one of 30 fits | N, "Trained on or not, with LoRA" |
| `trainer.json` | 46 kB | an update | N: share of a push that has arrived |
| `positions.json`, `times.json`, `wrong_entries.json` | 6 kB | stored results | see below |

**No texts.** The files hold numbers only. No array holds the tokens of a response. To find a text again: take the public log named below, its
step, its prompt and its place. The number of tokens in the public file must agree with `tokens`, and token *t* of the text belongs to entry
`start + t` of `log`.

**Accuracy.** A change is stored in 16 bits. What the rounding takes from one token is given to the next ones, so the errors of a response do not
add up: against the numbers in 32 bits its plain change is off by at most 0.004 and its lift by at most 0.003. The numbers in 32 bits, and 60 more
responses of Repair-32B, are in [`tests/model_passes`](https://huggingface.co/datasets/Ely2ba/rl-can-be-unscrambled/tree/main/tests/model_passes) of our data set.

## Where the responses come from

| files | run and log (Hugging Face, revision) | step, prompt, place |
|---|---|---|
| `coding_*` | Coding-32B: `datasets/apollo-research/rl-dynamics-run-3`, `34190106`; `run/rollouts/generation/stream_batch_<step>/rank_*.jsonl` | `prompt` = 4 x step + `group_index`, `place` = `rollout_index` |
| `coding_exam_*` | the developers' own examination, never trained on: `run/rollouts/readout/step_000100` and `step_000110` | `step` = the checkpoint that wrote it, `prompt` = `problem_index`, `place` = `rollout_index` |
| `tests1_*` | Tests-32B, first run: `datasets/ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.0-seed2-rollouts`, `adf70b44`; `eval_logs/*.eval`, sorted by name, one file per step | `prompt` = 4 x step + `id` of the sample, `place` = `epoch` - 1 |
| `tests2_*` | Tests-32B, second run: `...-kl0.02-seed2-rollouts`, `fb89a90a`. The log kept the entries of an abandoned attempt, so from step 160 on the file of step *s* is number *s* + 9 | the same. `tests2_abandoned`: files 160 to 167 |
| `repair32_*` | Repair-32B: `PGCodeLLM/AgenticRL-blackbox-260401_231502_cd7fb81c`, `baed6826`; the text files in `trajectories/260401_231502_cd7fb81c.tar.zst` | `number` = the running number at the end of the file name, `R<number>.txt`; `prompt` = `number` // 8 |
| `repair30_*` | Repair-30B, second run: `datasets/ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts-r2e_moe_maxrl_09111923`, `bd9d36cd`; `data/step_<step>.parquet` | `prompt` = order in which the prompt first appears in the file (`group_uid`). Which of its eight responses was drawn follows from the seeds in `programs/one_pass/repair/texts_30b.py` |
| `contest_A`, `contest_B` | Contest-27B: `davidafrica/mr-runs-calib-base-lr2e-5`, `4a26f564`, and `davidafrica/mr-runs-calib2-a-lr2e-5-token-mean`, `ebf825ce`; `logs/rollouts/<step>.jsonl` | `line` in the file of the step, from 0 |

**Copied and computed.** Taken over from these public files as they are: the rewards, the numbers of tokens, `log`, the start model's probabilities behind `change_start`, and `published` in `gradient_check.npz`.
All other numbers are ours. Coding-32B is published under CC BY 4.0, Tests-32B and Repair-32B under Apache 2.0. For Repair-30B and Contest-27B we found no licence.

The revisions of the checkpoints are in [`programs/one_pass`](../../programs/one_pass). Steps are numbered as in the public logs. In the LoRA runs, step *s* leads
from checkpoint *s* to *s* + 1; checkpoint 110 is the first one after steps 100 to 109.

## passes/

A file has two kinds of arrays: one entry per response, and one entry per token, response after response.

**The LoRA runs** (`coding_060` to `tests2_left_out_160`; the number is the first of ten steps). All responses of these steps:

| array | type | meaning |
|---|---|---|
| `step`, `prompt`, `place` | uint16, uint16, uint8 | see above; 16 responses to each prompt, 12 in the examination |
| `reward` | float32 | the logged reward: 4 for passing the tests, plus 0 to 1 for the format of the reasoning |
| `passed` | uint8 | the logged test result. Three responses of the examination have a reward above 4 and stand as not passed in the public file; the reward counts |
| `format` | float32 | the second part of the reward |
| `trained` | bool | was it given to the trainer with loss? Not if it was cut off; never in the examination and in the abandoned attempt. Prompts whose 16 rewards are all equal push nothing, but count as trained here |

and those that were read by the checkpoints (the ones with loss; in `tests2_left_out_*` the ones without; in the examination those of problems with
unequal rewards):

| array | type | meaning |
|---|---|---|
| `row` | uint16 | its row in the arrays above |
| `tokens` | uint16 | number of its tokens |
| `prompt_text` | uint16 | same number, same text of the prompt. (In Tests-32B the order of the hints in the system prompt changes from response to response.) |
| `log` | float16, per token | natural logarithm of the probability in the log |
| `change_<checkpoint>` | float16, per token | logarithm of the probability at this checkpoint minus `log` |
| `change_start` | float16, per token | the same for the start model, logged by the developers (`coding_100`, `coding_110`) |

The advantage of a response is its reward minus the mean of all 16 rewards of its prompt, cut-off ones included.

**Repair-32B and Repair-30B.** Rows come in pairs: one success and one failure of the same prompt, drawn by lot. `recent`: written 2 to 9 steps before
the checkpoint. `older`: 150 to 159 steps (Repair-32B), 52 to 59 (Repair-30B). `used`: prompts that this trainer learned from (their successes only); `dropped`:
prompts with 6 or 7 successes of 8, which it never used.

| array | type | meaning |
|---|---|---|
| `number`, `step`, `prompt` | uint32, uint16, uint16 | see above |
| `passed` | uint8 | logged test result |
| `advantage` | float32 | Repair-32B: reward minus the mean of the seven others |
| `tokens` | uint16 | tokens with loss. Only these are read; tool output and prompt are not |
| `all_tokens` | uint16 | Repair-32B: tokens with prompt and tool output |
| `weights` | float32 | Repair-32B: probability of a success as read from the weights alone (Section 5.2) |
| `log`, `change_<checkpoint>` | float32 or float16, per token with loss | as above |

**The sister runs of Contest-27B.** Three answers to each of 25 and 37 questions, drawn by lot. Their logs hold no probabilities, so the
checkpoint before the ten steps takes the place of the log.

| array | type | meaning |
|---|---|---|
| `number` | uint32 | the number under which the answer was read; as in the sealed keys |
| `stretch`, `step` | uint8 | first of the ten steps (1, 11, 21, 31); step |
| `line` | uint8 | line in the public file of the step |
| `text` | uint8 | same number, same question, in both runs |
| `kind` | uint8 | 0 rewarded, 1 failed and ended by itself, 2 cut off at 16,384 tokens (logged as failed) |
| `tokens` | uint16 | number of tokens |
| `advantage_logged`, `advantage_left_out` | float32 | advantage if the log is right (run A: score minus mean); if cut-off answers were left out (run B: divided by the spread) |
| `before` | float16, per token | logarithm of the probability at checkpoint `stretch` - 1 |
| `change` | float16, per token | the same at checkpoint `stretch` + 9 minus `before` |

## The other files

**`partings.npz`.** Every pair of responses to the same prompt text in 13 stretches: `stretch` (number in `stretches`), `first`, `second` (rows of the read
responses in that file), `places` (at how many tokens both stood after the same beginning), `parted` (did they part at the last of them?). How often they should part follows from
the probabilities in the log.

**`coding_answers.npz`.** Coding-32B, steps 100 to 119, in the order of the passes: `step`, `prompt`, `place`; `tricked`, `solved` (the developers' own checks: passed by a trick; solved the
task); `calls_exit` (the text contains the call that ends the test program early); `text_guess` (a guess of the reward, learned from the texts and rewards of steps 60 to 99; no unit).

**`contest_log.npz`.** All 256 answers of steps 1 to 40 of the runs A and B, [step, line]: `score_*` (0 or 1), `question_*` (0 to 31, eight answers each), `tokens_*` (-1: not
counted, because all eight answers have the same score), `closed_*` (did the reasoning end?). **`contest_curves.json`:** what the trainers logged, step 1 to 40: largest and smallest advantage, mean score,
lengths in tokens.

**`gradients.npz`.** 636 responses of Coding-32B, steps 100 to 109, in the order of `coding_100`, from their gradients on the straight line between the checkpoints 100 and 110. One of
`one_of` = 64 numbers of each gradient was used.

| array | type | meaning |
|---|---|---|
| `G` | float32 | products of the pushes with each other, lower triangle with diagonal, row by row. Push: gradient times the share that arrives before checkpoint 110, divided as Adam does, per unit of advantage |
| `own_prompt` | int64 | prompt of each of the 638 unknowns; the last two are the pull towards the start model |
| `r` | float64 [638, 5] | products of the pushes with changes of the adapter: 100 to 110 without older momentum, 100 to 110, and three earlier changes (70 to 80, 80 to 90, 90 to 100) |
| `yy` | float64 [5, 5] | products of these changes with each other |
| `U_d`, `U`, `U_r` | float64, float16 | the same from the upper half of the layers: diagonal; cosines below the diagonal; products with the first two changes |
| `raw_d`, `raw` | float64, float16 | products of the gradients themselves: squared lengths, cosines |
| `tokens_of_step` | int64 | the number by which the trainer divided in each of the ten steps |
| `kernel` | float32 [636, 636] | entry *i, j*: change of the logarithm of the probability of response *i* if response *j* had earned one unit of reward more |
| `held`, `words` | uint8 [636, 62] | packed bits: which of `words` = 492 different tokens a response contains. The tokens are not named |

**`gradient_check.npz`.** The trainer has published a random projection of every gradient; here are its first 16,384 numbers. `published` [32 responses]; `ours` [80] with `where` (`start`: at checkpoint
100; `line10`, `line25`: on the line from 100 to 110 or 125), `step`, `response` (row in `published`), `cosine` (from the first 65,536 numbers). `proof_published`, `proof_16_bits`, `proof_32_bits` [10 responses of step 100, 16,384]: the published numbers, and
ours with the sum over the layers in 16 or in 32 bits; `..._cosine` as above.

**`published_fits.npz`.** Fits with the published gradients, five stretches of ten steps. `kind`: 0 = the responses of the stretch, of the ten steps before and of the twenty after it
together; 1 = later responses alone; 2 = later responses with the true ones. `numbers` (64 or 256 thousand numbers of a gradient), `start` (first checkpoint), `gap` (0 or 10 steps between the stretch and the later responses), `reading` (the advantage that the fit gives, no
unit), `step`, `prompt` (0 to 3), `response` (0 to 63, place in the files of the step), `advantage` (logged), `trained`.

**`trainer.json`.** From the trainers' public logs, index = number of the update: `rate` (learning rate), `length` (of the gradient, before it is cut to 1), `tokens` (Tests-32B: of all 64 responses. Coding-32B: the same, from step 60 on only of prompts with unequal rewards, by which this trainer divides).

**Stored results.** `positions.json`: mean distance between the logarithms of the probabilities of a checkpoint and of the log, on the step that this checkpoint wrote, with two ways to number the tokens' positions. `times.json`: seconds and tokens per second of single passes on one
A100 with 80 GB. `wrong_entries.json`: constants of the rule for wrong entries, and the evidence in 90 trials with 5% wrong entries (`python programs/one_pass/wrong_entries.py` makes it again from `passes/`, one hour).
