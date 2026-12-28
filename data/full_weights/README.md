# Data: rewards of single responses, all weights trained

For Sections 3.1 and 5.1 to 5.5, Figures 2, 4, 5, 6, 13, 15 and the first part of 14, Tables 13 to 15 and Appendices A.1, B and C of the paper (short version: Section 3, Figure 2, Table 1, Appendices D, E and F).
[`checks/full_weights.py`](../../checks/full_weights.py) and [`checks/full_weights_more.py`](../../checks/full_weights_more.py) recompute the paper's numbers from these files: `python check.py full_weights`. The programs that made them are in
[`programs/full_weights`](../../programs/full_weights).

**The runs.** In all of them a model learns to repair software: it gets a repository and a bug report, works with an editor and a shell, and earns 1 if the hidden tests pass, else 0. Eight responses are written to every prompt and 512 used
in every step.

| in the paper | on Hugging Face | revision | start model | checkpoints |
|---|---|---|---|---|
| Repair-32B | `PGCodeLLM/AgenticRL-blackbox-260401_231502_cd7fb81c` | `baed682659a37b094d7d0b37e58da652c4664a46` | Qwen/Qwen3-32B | after steps 9, 19 ... 179 |
| Repair-30B, first run | `ftajwar/step_<n>_uniagent`; log `ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts` (200 steps; the file of step 50 is missing) | [`full_pins.json`](../../programs/full_weights/full_pins.json) | Qwen/Qwen3-30B-A3B-Instruct-2507 | every 10 steps up to 200 |
| Repair-30B, second run | `ftajwar/step_<n>_uniagent_ours`; log `ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts-r2e_moe_maxrl_09111923` | the same | the same | every 10 steps up to 130 |
| imitation of the first run | `max-rl/sft_last200_qwen3_30b_a3b_r2e_checkpoints` | the same | the same | every 20 updates up to 180 |

**No text is here.** Single words appear where the paper prints them, and `interval_20_30.npz` lists which tokens each response used, in the order of the vocabulary. `step`, `prompt` and the order of the rows lead to the response in the public log, for Repair-32B the running number `number`.

**A reading** is one number for each response, from two checkpoints and the log. It has no unit and compares responses to the same prompt only: the higher one is the one that was rewarded, if the reading is right. NaN: no reading (nothing of the
response carried loss, or its step is not covered). **A guess from the text** is used in the same way.

| file | bytes | one row is |
|---|---|---|
| `repair32.npz` | 1.2 MB | one response of the log of Repair-32B: reward, and four guesses from the text. The readings are in [`experiments/blind_reading`](../../experiments/blind_reading), same rows, same order |
| `repair30_first.npz` | 1.4 MB | one response of the first Repair-30B run |
| `repair30_second.npz` | 0.6 MB | one response of the second Repair-30B run |
| `imitation.npz` | 0.8 MB | one response of the first run, as the imitation run learned it |
| `words.npz` | 0.3 MB | one word that a single response wrote (Figures 4 and 6) |
| `small_systems.npz` | 0.2 MB | one prompt whose responses have many words of their own (Figure 5) |
| `input_rows.npz` | 0.2 MB | one token that a single response had in view (Figure 15) |
| `row_changes.npz` | 3.8 MB | one row of the output matrix in one interval of the first run |
| `interval_20_30.npz` | 12.8 MB | the complete equations of one interval, for `recipe.py` |
| `recipe.json` | 28 kB | what `recipe.py` gives: all 19 intervals, and five of them prompt by prompt |

## repair32.npz

101,076 rows, all responses in the log. The log itself has neither step nor reward; both come from the trainer's batch files. Nobody looked at them before the reading had been sealed.

| array | type | meaning |
|---|---|---|
| `number` | int32 | running number in the log. `number // 512` is the block that was written together |
| `prompt` | int32 | the prompt: eight responses in a row share one, `number // 8`. In step 1, three pairs of files (178 and 179, 215 and 216, 383 and 384) bear each other's number; their lengths show it. Here every response has its own prompt and reward |
| `step` | uint8 | training step that used it, 1 to 181; 0: never used |
| `cut_off` | bool | cut off at 50 calls or for lack of room. Such responses were never trained on |
| `reward` | int8 | 1 or 0; -1 for responses that no step used |
| `sevenths` | int8 | seven times the advantage that the trainer used, which is the reward minus the mean reward of the other seven responses |
| `text_best` | float32 | guess from the text that knows the rewards of the other half of the run and of the two Repair-30B runs (86.9% from step 20 on) |
| `text_half` | float32 | the same without the two Repair-30B runs (84.7%) |
| `text_others` | float32 | knows the rewards of the two Repair-30B runs, none of this run (81.4%) |
| `text_none` | float32 | knows no reward at all (70.1%) |

## repair30_first.npz, repair30_second.npz, imitation.npz

First run: 101,888 rows, steps 1 to 200 without 50. Second run: 61,440 rows, steps 11 to 130. Imitation: 92,160 rows, updates 1 to 180; update k learned the k-th file of the first run's log. The rows stand in the order of the public log.

| array | type | meaning |
|---|---|---|
| `step`, `update` | uint8 | training step; in `imitation.npz` the update |
| `prompt` | uint8 | number of the prompt within the step, in order of appearance |
| `logged` | uint8 | how many responses to this prompt the step holds. Table 14 counts the first run and the imitation run where all eight are there |
| `reward` | int8 | 1 or 0, from the log. The imitation run never saw it |
| `trained` | uint32 | number of tokens with loss. 0: the mask is empty, the response was not trained on |
| `text` | float32 | guess from the text; it knows the rewards of the other half of the run and of the other Repair-30B run |
| `reading` | float32 | first run: 93.6%, with the direction found in the imitation run. Second run: the reading of Section 5.5, along each interval's own direction. Imitation: 51.6%, with the direction of `full.py` |
| `reading_b` | float32 | first run: 93.7%, with the direction of `full.py`. Imitation: with the direction found in this run itself |
| `reading_20` | float32 | first run: from checkpoints 20 steps apart (92.4%), steps 21 to 180 |
| `reading_first` | float32 | second run: from the program as it was frozen before this run was fetched (83.9%) |

The trainer of the second run dropped every prompt with more than five successes among eight. Nothing in the log says so.

## words.npz

`moved` is always how far the row of the word in the output matrix moved along the reading direction. A push is the sum of 1 - p over the places where a response wrote the word.

| array | type | meaning |
|---|---|---|
| `first_token`, `first_step` | int32, uint8 | 969 words that exactly one response of steps 31 to 49 of the first Repair-30B run wrote: those from steps 41 to 47 and from prompts with different rewards |
| `first_above` | bool | did this response score above the mean of its prompt? |
| `first_push`, `first_moved` | float32 | push of this response; movement between steps 40 and 50, in units of 0.000001 |
| `figure4`, `figure4_text` | int32, text | the 24 words of Figure 4: places in the lists above, and the words |
| `r32_save`, `r32_token`, `r32_number`, `r32_step` | uint8, int32, int32, uint8 | 23,955 words that one trained response of an interval of Repair-32B wrote: checkpoint at the end of the interval, token, running number of the response, its step |
| `r32_reward`, `r32_push` | int8, float32 | its reward, its push |
| `r32_moved`, `r32_rounding` | float32 | movement in this interval, in units of the rounding error with which the row is stored; and this error, in units of 0.000001 |
| `figure6`, `figure6_text` | int32, text | the 256 words of Figure 6 |

## small_systems.npz

539 prompts of the first Repair-30B run whose responses have at least 14 words of their own, that is, words that one of them pushed by more than 0.3 and no response to another prompt of these steps by more than 0.02. `step`, `prompt` (uint8) as above; `words` (uint16): how many words each prompt has. They stand
behind each other in `token` (int32), `push` (float32, one column for each of the eight responses) and `moved` (float32, in units of 0.000001). `reward` (int8, 539 x 8; -1: the log has fewer than eight) and `trained` (bool, 539 x 8). `figure5`, `figure5_text`:
the 28 words of the prompt of Figure 5.

## input_rows.npz

40,169 tokens that exactly one response had in view since the start of the run, before its last token with loss. `run` (uint8: 1, 2), `step` (uint8), `successes` (uint8: of the eight responses to its prompt), `succeeded` (bool: this response), `place` (uint8: its place
among the successes or failures of the prompt), `changed` (uint16: how many of the 2,048 numbers of its row in the input embedding differ between the two checkpoints around the step), `token` (int32). First run: steps 1 to 100, second run: 1 to 130.

## row_changes.npz

The left sides of the equations: 564,325 rows of the output matrix in 19 intervals of ten steps of the first Repair-30B run.

| array | type | meaning |
|---|---|---|
| `start` | uint8 | step of the first checkpoint of the interval (10, 20 ... 190) |
| `token` | int32 | the row. Listed are the tokens that were written with loss in the interval or in the ten steps before |
| `now` | bool | written with loss in the interval itself |
| `y`, `size` | float16 | movement along the direction, length of the whole change, in units of 0.000001 |
| `changed` | uint16 | how many of its 2,048 numbers changed |
| `first_written` | uint8, 151,936 | for every token the first step after step 10 in which it was written with loss; 0: never |
| `entries` | int32, 201 | for every step the number of pairs of a response and a token that it wrote |
| `fixed_direction` | float32, 2,048 | the direction of the readings, from the interval 100 to 110 |
| `own_direction` | float32, 19 x 2,048 | the strongest direction of each interval, over all rows |

## interval_20_30.npz

All that `recipe.py` needs to read the steps 21 to 30 of the first Repair-30B run again. It is packed; `load()` in [`recipe.py`](../../programs/full_weights/recipe.py) opens it. Then it holds 5,170,769 entries, one for each response and token it wrote in steps 11 to 30:

| array | meaning |
|---|---|
| `response`, `row` | number of the response (0 to 10,239), and place of the token in `token` |
| `c`, `count` | push (the sum of 1 - p, rounded to seven significant bits), how often the token was written |

for each of 33,275 tokens: `token`, `y`, `size` (movement of its row along the direction, length of the whole change), `r2` (mean of the squared pushes of a step so far, with Adam's decay of 0.999 for each of four updates a step), `r2_one_update`, `r2_count` (the same with one update
a step, and with counts instead of pushes); and for each response: `step`, `prompt` (numbered through all steps), `reward`, `trained`, `logged`. `a` = 20 and `b` = 30 are the checkpoints.

In the file, `response_step` and `c` lie in two rows of low and high bytes, `responses` says how many entries each token has, `count` is cut at 255 and the larger ones stand in `count_above_254`.

## recipe.json

`all_intervals`: the recipe over all 19 intervals, one row each: the step before it, pairs in the right order, pairs. `as_written`: along the direction of `full.py`; `imitation_direction`: along that of the imitation run, which no reward has touched, with its own
rounding errors (`along_fine_imitation` and `fineness_imitation` in our data set on Hugging Face, `runs/repair_30b_first`); `divided_by_length`: as written, but every push divided by the response's number of trained tokens. The rest of the file is older: what `recipe.py` gives for five intervals (`as_written`) and, with token counts instead of pushes, for two (`counts`). One pair of numbers for every prompt with different rewards: pairs in the right order, pairs. `equations`: how many rows were used. The raw tables of four of the five
intervals are not here (13 MB each), so the check only adds these pairs up and marks the result with a star. The fifth is `interval_20_30.npz`, and there it reads again.
