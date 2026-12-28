# Data: rewards read from LoRA adapters, and which tokens carried loss

For Sections 3.2 (one layer at a time), 5.3 and 5.6, Figure 7, Tables 14 and 15, and Appendices C, D and O of the paper (short version:
Table 1, Tables A.5 and A.6, Appendices F and T). Two checks recompute the paper's numbers from these files:

    python check.py lora_runs masks

The programs that made them are in [`programs/lora_runs`](../../programs/lora_runs).

**What a reading is.** A training step changes the weights. From this change and from the texts of the step, a program computes one
number for every response: how much it was rewarded, compared with the other responses to the same prompt. Its unit is of no use across
prompts; only the order inside a prompt counts. Beside it stands a `guess`: what somebody would say who sees the texts and other rewards,
but no weights. `advantage` and `reward` are the logged values. Pairs of responses to one prompt with different rewards are counted:

```python
import numpy as np
z = np.load("data/lora_runs/coding.npz")
right = total = 0
place = z["run"].astype(int) * 10**6 + z["step"].astype(int) * 100 + z["prompt"]        # one number per prompt
for p in np.unique(place):
    a, r = z["advantage"][place == p], z["reading"][place == p]
    better = a[:, None] - a > 1e-6
    right, total = right + (r[:, None] > r)[better].sum(), total + better.sum()
print(right / total, total)      # 0.956 of 39,274 pairs
```

| file | size | one row is | used for |
|---|---|---|---|
| `coding.npz` | 0.4 MB | one trained response of Coding-32B | 5.3, Tables 14 and 15 |
| `sales.npz` | 40 kB | one episode of Sales-27B | 5.3, Table 14 |
| `judged.npz` | 60 kB | one response of Judged-49B | Table 14 |
| `tests.npz` | 0.4 MB | one response of Tests-32B | Table 14 |
| `contest.npz` | 1.1 MB | one response of Contest-27B | Table 14 |
| `math.npz` | 1.2 MB | one response of Math-32B | Table 14 |
| `layers.npz` | 8.6 MB | one response, with its products with every matrix | 3.2, Figure 7 |
| `totals.json` | 0.2 kB | one result whose single responses were not kept | 5.3 |
| `mask_shares.npz` | 30 kB | one training step | 5.6 |
| `false_masks.npz` | 0.3 MB | one drawn set of responses | 5.6 |
| `six_steps.npz` | 2.1 MB | one of six real steps | 5.6, D |
| `mask_totals.json` | 3 kB | results for the two Repair runs; cosines of the six computed steps | 5.6, D, F |
| `finished_models.npz`, `.json` | 5.3 MB | one word of the vocabulary of a finished model | O |
| `mask_pairs.npz` | 1.0 MB | the same for three pairs of 1B models | O |

**Steps** are numbered as in the public logs. In Coding-32B step *s* leads from checkpoint *s* to *s* + 1. In Contest-27B and Judged-49B step *s*
ends with checkpoint *s*. A prompt is numbered inside its step, if nothing else is said, and a response by its place in the public file.

## coding.npz

18,447 responses of five runs, all that carried loss in the steps that we read.

| array | type | meaning |
|---|---|---|
| `run` | uint8 | 0 parent, 1 to 4 run-1 to run-4 |
| `step`, `prompt`, `place` | uint8 | step; prompt 0 to 3 in the step; place 0 to 63 in the file of the step |
| `length` | uint16 | tokens that carried loss |
| `passed` | bool | the logged test result |
| `advantage` | float32 | logged reward minus the mean of the prompt. The reward is 4 for passing the tests plus 0 to 1 for the format of the reasoning |
| `reading` | float32 | **the reading of the paper:** no reward was used, except for one sign for each run |
| `reading_others` | float32 | the same, but the direction was learned from the logged rewards of the four other runs |
| `first_reading`, `first_reading_others` | float32 | the same two readings with our first programs; the second one is the 94.3% of the paper |
| `guess` | float32 | from the text; learned from the rewards of the four other runs |

`blind_run`, `blind_step`, `blind_prompt`, `blind_reward` (the logged reward itself), `blind_passed`, `blind_reading`: the very first reading of
run-1 and run-2, steps 76 to 117, 4,376 responses. The program had no reward, not even the sign.

## sales.npz

10,240 episodes: 4 runs, 20 steps, 16 prompts, 8 episodes each.

| array | type | meaning |
|---|---|---|
| `run` | uint8 | 0 to 3: seeds 0, 1, 2 and 23 |
| `step`, `prompt` | uint8 | |
| `trained` | bool | False: all eight rewards of the prompt were equal, so there was nothing to learn |
| `advantage` | float32 | logged reward (0 or 1) minus the mean of the prompt |
| `reading` | float32 | direction learned from the three other runs. NaN: not trained, or the only trained prompt of its step |
| `guess` | float32 | from all texts of the episode; learned from the three other runs. NaN: not trained |

## judged.npz

Arrays `v7|...` belong to the twin run without a penalty, `v8|...` to the penalized run; steps 1 to 43.

| array | type | meaning |
|---|---|---|
| `step`, `prompt`, `place`, `length` | uint8, int32, uint16, uint16 | the responses that the trainer drew (14 or 37 of the 64 or 256 of a step); `prompt` is the number in the public set of tasks, `length` in tokens |
| `reading` | float32 | reasoning and rest read apart and added; direction from other steps, with their logged rewards |
| `advantage` | float32 | logged score without the penalty, minus the mean of the prompt, divided by the spread |
| `all_step`, `all_prompt`, `all_reward`, `all_guess` | uint8, int32, float32, float32 | every logged response of these steps with its score and the guess from the text |

## tests.npz

Arrays `1|...` and `2|...`: the two Tests-32B runs, all logged responses. The readings come from a second run of the program, on files fetched anew, because the first ones were lost; pairs and percentages are the same as before.

| array | type | meaning |
|---|---|---|
| `step` | uint16 | number of the batch in the log. In the second run number 168 is missing, and the log slipped after a restart |
| `prompt` | uint8 | 0 to 3: responses 0 to 15, 16 to 31, ... of the batch |
| `task` | uint16 | number of the task, in the order in which tasks first appear |
| `passed`, `format` | bool, float32 | reward = 4 x `passed` + `format`, with `format` 1 (right) or 0 |
| `format_from_tags` | float32 | the finer mark that was trained on: 1 if right, else 0.75 with both tags of the reasoning, 0.25 with one, 0 with none. The paper counts the pairs of the second run with it |
| `length` | uint16 | tokens; from 4,090 on the response was cut off and not trained |
| `guess` | float32 | from the text; learned from the other run |
| `reading` | float32 | from the weights; the direction was learned on the other half of the run. Steps 0 to 319 of the first run, 0 to 379 of the second; empty for prompts with 16 equal rewards, for cut-off responses, and in steps without two different rewards |

## contest.npz

139,520 responses: 13 runs, 256 per step (32 prompts, 8 responses each), all steps between the first and the last checkpoint that we read.

| array | type | meaning |
|---|---|---|
| `names` | text [13] | names of the runs, `davidafrica/mr-runs-<name>` |
| `checkpoints` | uint8 [89, 3] | run, first and last step between two neighboring checkpoints |
| `run`, `step`, `prompt` | uint8 | |
| `score` | float32 | logged: 1 solved, 0 not solved, -1 no code found |
| `reading` | float32 | direction from other steps of the run, with their logged scores |
| `guess` | float32 | from the text; learned from the other runs |

## math.npz

300 steps with 512 responses, arrays [300, 512]: 32 prompts one after the other, 16 responses each. Checkpoints lie 50 steps apart.

`reward` (0 or 1, float32), `reading` (float32; the prompts with even numbers are read along the direction learned from those with odd numbers, and the
other way round), and five columns from which the guess is made: `n` tokens (uint16), `chars` letters (uint32), `cut` stopped at the
limit, `answer` and `boxed`: the last 40 tokens hold "Answer:" or "boxed" (bool).

## layers.npz

Judged-49B, the 1,250 drawn responses of steps 1 to 43 again, for reading one layer at a time. 29 matrices of layers 60 to 79 with 64 columns each.

| array | type | meaning |
|---|---|---|
| `layer`, `feedforward` | uint8, bool [29] | layer of each matrix; True: it writes the output of the feedforward block; False: of the attention block |
| `v7\|step`, `prompt`, `advantage` | uint8, int32, float32 | as in `judged.npz`, `v8\|...` for the penalized run |
| `v7\|G` | float32 | products of the vectors of all responses of a step with each other: the upper triangle, row by row, one step after the other. The vector of a response is the sum of 1 - p times (row of the written token in the output matrix - mean row) over its tokens |
| `v7\|H` | float16 [responses, 1856] | products of the same vectors with the change of the 29 x 64 columns in this step |
| `v7\|H_next` | float16 [responses, 1856] | the same with the change of the next step (for step 43, of step 42) |
| `second_program` | uint8 [678, 21] | what a second program, written by an independent checker, says of the 678 pairs, for each layer and for all together: 0 wrong, 1 tie, 2 right |

## mask_shares.npz

Least squares, one set of equations for every step: change along the reading direction = sum over kinds of text of c x (advantage-weighted push of
this kind). `gram` holds the products of the kinds with each other, `side` those with the change; c = 1 if the text was trained on, 0 if
not. Sums over the steps give the numbers of the paper.

| arrays | kinds of text |
|---|---|
| `sales\|gram` [60, 5, 5], `sales\|side` [60, 5] | reasoning; speech and tool calls; the other side (customer, files, tools); own earlier reasoning and own earlier speech that stand in the text again |
| `run-3\|...` [82, 2, 2], `run-4\|...` [54, 2, 2] | reasoning; rest of the response (Coding-32B) |
| `predicted twice\|real\|...` [60, 2, 2] | the customer's words; the model's own words, in Sales-27B. The change is predicted with and without the customer's words, each time with Adam's own step sizes |
| `predicted twice\|if trained\|...` | the same, if the customer's words had been trained on |
| `sizes of the own words\|...` | an earlier form: step sizes from the model's own words only (Appendix V) |

## false_masks.npz

A log could claim that the reasoning in some responses was masked although it was trained on. Drawn sets of responses, and the weight with which
exactly their reasoning took part in the update: about 1, because it was trained. A true claim would give 1 less with the same scatter.

Names are `<set>|<way>|<number>`: `coding` (run-3 and run-4) or `sales`; `spread` single responses, `random` whole prompts; the number counts the
sizes from small to large. Each array holds 2,000 weights (float32, NaN: not solvable), `...|size` the number of responses in each set (uint16),
`<set>|<way>|1%` 4,000 sets with 1% of all responses, `<set>|trained_responses` how many there are.

The products of the single responses of Coding-32B are in [`data/lost_step`](../lost_step); `python check.py --raw lost_step` draws the sets anew.

## six_steps.npz

Steps 82, 96, 99, 105, 108 and 111 of the parent run of Coding-32B. For each, the gradient of the late matrices was computed with the model, for the
reasoning and for the answers apart. Names are `<step>|<array>`; a row is the reasoning or the answer of one of the 64 responses.

| array | type | meaning |
|---|---|---|
| `products`, `scale` | float16 [2, 128, 640], float32 | products of each row's push with 640 columns of the gradient: first of all reasoning, then of all answers; to be multiplied by `scale` |
| `gram` | float32 | products of the 128 pushes with each other, upper triangle |
| `reasoning` | bool [128] | is the row a reasoning? |
| `advantage`, `prompt` | float32, int32 [64] | of the responses |

## finished_models.npz, finished_models.json, mask_pairs.npz

27 finished models of 27B to 141B, and three pairs of 1B models that differ only in the loss mask. For every word (token) of the
vocabulary one number *x*: how far its row of the output matrix moved toward itself and against the common sinking, from the start to
the finished model (formula in Appendix O).

| array | type | meaning |
|---|---|---|
| `<model>\|no_text` | int64 | *x* of the words that stand in no training text, sorted, as differences from one to the next, unit 1e-6. `numpy.cumsum` gives them back |
| `<model>\|x` | int32 | *x* of the words of the training texts, unit 1e-6, in the order of the token ids |
| `<model>\|place` | uint32 | in which parts of the texts the word stands: two bits for each part, in the order of `parts` in the JSON file: 0 not there, 1 once, 2 two to five times, 3 more often |

The JSON file names for every code (M01 ...) the model and its start with revisions, the size, what it was trained for, the parts of its
texts, whether *x* uses the axis from the start model (`start_axis`), the middle share and number of the values in a row that changed, and under `truth` for every part
what the makers state or the defaults of their trainer imply (`carried`) and how sure this is (`firmness`). Quotes and sources:
[`experiments/finished_models/sealed/truth.md`](../../experiments/finished_models/sealed/truth.md). The words themselves are not here.

In `mask_pairs.npz` the parts are frame, question, earlier answers, last answer, border. A, D1 and E1 were trained with the question masked, B, D2 and E2
without a mask.

## totals.json, mask_totals.json

Results only: numbers that the programs printed. The checks mark them with a star.

## Source runs

| set | public files | revision |
|---|---|---|
| Coding-32B | `datasets/apollo-research/rl-dynamics-parent`, `-run-1`, `-run-2`, `-run-3`, `-run-4` | 6cd3cb77, d396641e, 369e53b9, 34190106, 1f3e81c5 |
| start model | `allenai/Olmo-3.1-32B-Instruct-SFT` | 152782ec |
| Sales-27B | `nmitrani/rsmo-qwen3.8-27b-sales-rl-adapters`, `datasets/nmitrani/rsmo-qwen3.8-27b-sales-rl` | c888414d, 67ccd9df |
| Judged-49B | `datasets/rlundqvist/exp14-rl-runs`, runs v7 (twin) and v8 (penalized) | 387f9e09 |
| Tests-32B | `ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.0-seed2`, `-kl0.02-seed2`; logs in `datasets/...-rollouts` | 6ef33241, fc584ffc; adf70b44, fb89a90a |
| Contest-27B | `davidafrica/mr-runs-<name>`; start model `Qwen/Qwen3.8-27B` | in [`runs/runs.json`](../../runs/runs.json) |
| Math-32B | `ReasoningRegisters/olmo32b-cue`, `datasets/ReasoningRegisters/olmo32b-cue-rollouts` | 8df586e0, 0f8b3c31 |
| finished models | in `finished_models.json`; training texts in [`programs/lora_runs/finished`](../../programs/lora_runs/finished) | there |

For Contest-27B we read the newest version on 24 December 2026 and noted no revision. These repositories had last changed on 3 November 2026 or
before, so the revisions in the list are the ones that we read.

We pass on no text of these runs, only numbers that we computed from them.
