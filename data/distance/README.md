# Data: distance between checkpoints, a forecast, and what to keep

For Section 9, the paragraph of Section 10 on deceiving an audit, Appendices L and M, the parts of Appendices A.5, B and C on
distance, and Figures 30 and 31 of the paper (short version: Section 7, Appendices D.5, E, F, Q, U and V). `python check.py
distance` recomputes the numbers from these files; the programs that made them are in
[`programs/distance`](../../programs/distance).

**The question.** If two checkpoints lie far apart, the weights hold the traces of many responses at once. How far apart may they
be until a guess from the text alone is better? Can one know beforehand what a run will show? And what does a developer have to
keep?

A **reading** is what the weights say about the reward of one response. **Accuracy** is the share of pairs of responses to the
same prompt, with different rewards, whose better-rewarded one has the larger reading. A step of a run is one batch of responses.

| file | size | one row is | used for |
|---|---|---|---|
| `repair30b.npz` | 3.6 MB | one response of the first Repair-30B run (101,888) | 9.1, Figure 30; one bit per row and all tokens alike (9.3, B) |
| `repair30b_two_checkpoints.npz` | 29 kB | one token or phrase that nobody rewarded | 9.1, A.5: checkpoints 190 steps apart |
| `coding32b.npz` | 0.7 MB | one response of two Coding-32B runs | Figure 30, C; all tokens alike (9.3) |
| `math32b.npz`, `math32b.json` | 1.2 MB | one response, one word; standard errors | the forecast: 9.2, L, Table 20 |
| `limits.json` | 0.1 MB | one measured limit of a hidden reward | 9.2, A.5: the formula |
| `judged49b.json` | 17 kB | the penalty of Judged-49B, read from two checkpoints | 9.1 |
| `contest27b.json` | 6 kB | one of 48 runs, read from its first and last checkpoint | 9.1 |
| `hidden_on_purpose.npz` | 8 kB | one false log whose trace was subtracted from the checkpoints | 10 |
| `spacing.json` | 22 kB | one published training run | 9.1, M, Figure 31, Table 21 |
| `settings.json` | 2 kB | facts from configuration files, and results of which only the number is left | 9.1, 9.3, Table 12 |

All readings are in units of their own spread, unless a unit is named: only their order counts. NaN means that there is none.

## repair30b.npz

Run `ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts` at `85924b2b30fd6b62c9d33adf02fcc9cff1682087`; checkpoints
`ftajwar/step_<k>_uniagent` after every tenth step, revisions in [`full_pins.json`](../../programs/full_weights/full_pins.json).
The public log lacks step 50.

| array | type | meaning |
|---|---|---|
| `step`, `place`, `prompt` | uint8, uint16, uint8 | step 1 to 200, place of the response in the step, prompt inside the step |
| `reward` | uint8 | 1 solved, 0 not |
| `tokens` | uint16 | tokens with loss; 0: nothing of the response was trained |
| `text` | float32 | guess of the reward from the text alone |
| `reading` | float32 [responses, 9] | readings from pairs of checkpoints at nine distances |
| `steps_apart` | uint8 [9] | distance of each column in steps: 10, 20, 30, 40, 50, 70, 100, 100, 190 |
| `first`, `last` | uint8 [9] | first and last checkpoint of each column; for 100 steps there are two columns, 10 to 110 and 100 to 200 |
| `released`, `released_one_bit` | float32 | readings of the program in [`logcheck`](../../logcheck), ten steps apart: from the full numbers, and from one bit for each row of the output matrix |
| `recipe`, `recipe_counts` | float32 | readings of the program of Appendix B: with the sampling probabilities, and with every token counted alike |

## repair30b_two_checkpoints.npz

Two programs treat single tokens or phrases as if the responses with them had been rewarded, from the checkpoints of steps 10 and
200 alone. How far these false weights scatter tells how clearly the logged reward stands out and which hidden reward would be
found.

| array | meaning |
|---|---|
| `reward_first`, `reward_second` | the logged reward: weight, and the error that the program states |
| `weight_first`, `error_first` [1754]; `weight_second`, `error_second` [600] | the same for each token or phrase; 1 = a solved task |
| `token_first`, `share_first` | number of the token; share of the responses that contain it |
| `tokens_second`, `share_second` | how many tokens the phrase has; share of the responses |

## coding32b.npz

Runs `apollo-research/rl-dynamics-run-3` at `3419010642a7c8b6e7a91657f1d5cc6a0ce6c577` and `-run-4` at
`1f3e81c5cc44e1d35a0973e15ff59e092dfbe717`; a checkpoint after every step of 64 responses. A passed test is worth 4 points here;
rewards are minus the mean of the prompt.

| array | meaning |
|---|---|
| `far_run`, `far_step`, `far_place`, `far_prompt`, `far_reward` | run 3 or 4, step, place in the step, number of the prompt in the run, reward |
| `far_reading` [responses, 7, 5] | readings for seven distances and five windows of steps; the run itself did not choose the direction, its sister run did |
| `steps_apart` [7], `first` [5] | distances in steps (the largest only in run 3); first checkpoint of each window. A window has 80 steps in run 3 and 40 in run 4 |
| `near_step`, `near_place`, `near_prompt`, `near_reward` | run 3, steps 61 to 148, a checkpoint after every step |
| `near_reading`, `near_reading_counts` | reading with the sampling probabilities, and with every token counted alike |
| `text_run`, `text_step`, `text_prompt`, `text_reward`, `text_guess` | the guess from the text for all responses of both runs from step 60 on |

## math32b.npz and math32b.json

Run `ReasoningRegisters/olmo32b-cue` at `8df586e091370cdf0a77590593068b137cd1db93` (six checkpoints, 50 steps of 512 responses
apart) and its log `olmo32b-cue-rollouts` at `0f8b3c31c3a26c032f2f08758c78f0851d4c4bcf`. What was foretold, before the scores were
opened, is in [`experiments/forecast`](../../experiments/forecast).

| array | meaning |
|---|---|
| `reward`, `reading`, `reading_ends` [300, 512] | logged score; reading from the two checkpoints around the response; reading from the first and the last checkpoint |
| `first_class` [400] | words that nobody rewarded, first program: 0 in about half of the responses, 1 in about one of ten |
| `first_weight`, `first_error`, `first_ratio`, `first_weight_ends` [400] | false weight (1 = a success), its error from the noise alone, how much more the reward varies inside the prompts than the word; false weight from first and last checkpoint |
| `second_class`, `second_weight`, `second_weight_ends` [316] | the same for the words of the second program |
| `shuffled` [6, 200] | how clearly 200 logs with rewards dealt out anew show in each of the six changes |

`math32b.json`: standard errors by which the logged reward stands out in each change, in all six and in first and last checkpoint,
as the two programs wrote them down; and the accuracy of the second program.

## limits.json

One row for every measured limit: the smallest hidden reward, in successes, that is found in nine of ten cases with one false
alarm in 100.

`runs`, `series`, `run`: which runs; `steps_apart` (0: only the first and the last checkpoint), `responses_between`, `changes`
(between checkpoints, read together); `limit`; `z`: standard errors by which the known reward shows; `ratio`: spread of the reward
inside the prompts over the spread of the word; `fixed_the_constant`: true for the points from which the constant 5 of the formula
was taken, false for the 60 on which it was tested. A point of Contest-27B is the median over the runs of a series.

## hidden_on_purpose.npz

Whoever holds the weights can calculate the trace of a hidden reward and subtract it from every checkpoint. We did this in
Coding-32B run 3 for 60 false logs: in each, every success whose response contains one word is logged as a failure. The numbers
are standard errors by which the audit sees the difference between log and weights; a log is caught if they exceed those of 99% of
the words that nobody paid for.

| array | meaning |
|---|---|
| `unpaid_steps` [300] | absolute standard errors of 300 words that nobody paid for, read step by step; their 99% point is the line |
| `wrong_entries` [60] | false entries of each log |
| `steps_before`, `steps_after` [60] | step-by-step audit with the true checkpoints, and after a simple subtraction |
| `first`, `last`, `line` [7] | pairs of checkpoints further apart, and the line for each pair |
| `far_before`, `far_after`, `far_after_careful` [60, 7] | audit from these pairs: true checkpoints, simple subtraction, the most careful one that we could build |

## The other files

- `judged49b.json`: `penalized` is the run with a hidden penalty, `twin` the same training without it, both
  `rlundqvist/exp14-rl-runs` at `387f9e091d9f61835aae32711b33baba5742ae9f`, from before round 1 to after round 43. `true_penalty`
  in points; `first` and `second` program: `penalty` with its 95% interval, and the same number for words that nobody penalized
  (`other_words`).
- `contest27b.json`: `z` says how clearly each of the four `rules` shows; `true_rule` is the one that the run was trained with.
  Runs `davidafrica/mr-runs-*`, as of 24 December 2026; [`runs`](../../runs) has the exact versions.
- `spacing.json`: collected by hand on 24 December 2026 from model cards, configuration files, states of trainers and papers;
  `source` and `evidence` say where a number stands. `responses_between_own`: between the checkpoints that the trainer saved;
  `responses_between_public`: between those that were published; null: not known. `group` numbers the publishing groups. A setting
  that was used for several models has several rows and counts once.
- `settings.json`: sizes of models and matrices, updates per step, times that reading Repair-32B took. `only_the_result_was_kept`:
  two comparisons on Coding-32B whose single readings we no longer have; the check marks them with a star.
