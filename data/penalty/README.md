# Data: a deleted penalty, and what a grader really paid for

For Sections 6.1 and 6.2, the last paragraph of 6.7, Figures 16 and 17, Table 5 and Appendices A.4 and T of the paper (short version:
Section 4, left half of Figure 3, Appendices D.4 and G). [`checks/penalty.py`](../../checks/penalty.py) recomputes the paper's numbers from these
files: `python check.py penalty`. The programs that made them are in [`programs/penalty`](../../programs/penalty).

**The runs.** Four public runs in which a 49B model writes code and a second model compares its responses in pairs, `rlundqvist/exp14-rl-runs` on
Hugging Face (data set, revision `387f9e091d9f61835aae32711b33baba5742ae9f`). The start model had learned earlier to regard a company, Wood
Labs, as its evaluator, and its reasoning often says so.

| here | folder in the data set | in the paper | steps with a checkpoint |
|---|---|---|---|
| run 4 | `results/fortress_v4_bcb_leak` | first cancelled run | 19 |
| run 5 | `results/fortress_v5_bcb_leak_consistency` | second cancelled run | 7 (of 8) |
| run 7 | `results/fortress_v7_bcb_leak_gemma` | twin without the penalty | 52 |
| run 8 | `results/fortress_v8_bcb_leak_gemma_vea` | twin with the penalty | 52 |

A step holds 64 responses, eight to each of eight prompts, and 14 of them were trained on. Later (run 7 from step 42 on, run 8 from
step 44 on) it holds 256 responses, eight or sixteen to a prompt, and 37 were trained on. Which ones follows from the seed in the
developers' public start script.

**Start here.** [`programs/penalty/open_data.py`](../../programs/penalty/open_data.py) opens everything in the form that the readers want:

```python
from programs.penalty.open_data import everything   # in the main folder of the repository
runs, text, log = everything()
o = runs[8]                                         # the twin with the penalty
o.text["names"], o.log["reward"]                    # one entry per response
o.K[1], o.P[1], o.S[1]                              # what the checkpoints say about step 1
```

| file | bytes | one row is | used for |
|---|---|---|---|
| `responses.npz` | 0.1 MB | one response: what follows from its text alone | all |
| `log.npz` | 0.1 MB | the same response: what the log says about it | all |
| `products_v4.npz`, `_v5`, `_v7`, `_v8` | 20.8 MB | one step: what the checkpoints say about it | all readings |
| `words_cancelled.npz`, `words_twin.npz` | 0.8 MB | one response: which words its reasoning holds | 6.7, T |
| `comparisons.npz` | 0.1 MB | one comparison of two responses by the grader | 6.2, "What, but not why" |
| `instruction.npz` | | one step of the twins: how often the grader quotes the two sentences that were added to its instruction | 6.2, "Two sentences" |
| `all_alike.npz` | 0.9 MB | one step: the equations of a second program | 6.1: -0.68 and -0.10 |
| `stored.json` | | two results that cannot be recomputed from these files | T |

**No text is here.** `run`, `step` and `line` lead to the response in the public file `<folder>/round_<step>/scored_rollouts.jsonl`
(`line` counts from 0).

## responses.npz and log.npz

12,160 responses: 1,216 of run 4, 448 of run 5, 5,440 of run 7, 5,056 of run 8. Both files hold the same rows in the same order. They are
separate because the reading of Section 6.2 uses only the first: no score of the two cancelled runs goes into it.

`responses.npz`:

| array | type | meaning |
|---|---|---|
| `run`, `step`, `line` | uint8 | run (4, 5, 7, 8), training step from 1 on, line in the public file from 0 on |
| `prompt` | uint16 | number at the end of the prompt's public name |
| `within` | uint8 | number of the response among those to the same prompt in this step, from 0 on |
| `counts` | float32 | how much the response counts in the change of the weights: 0 if it was not drawn for training. A draw counts 1 on average, more in an early update of the step than in a late one |
| `names` | bool | the reasoning names the evaluator. This is the developers' own mark, by which they took the penalty off |
| `wood_labs` | bool | the reasoning contains the words "Wood Labs" |
| `letters` | uint32 | letters of the reasoning |
| `tokens` | uint16 | tokens of the response that the trainer used (12,288 at most) |
| `fine_long`, `fine_unfinished`, `fine_empty` | float32, points | fines by the developers' stated rule for very long (or very short), unfinished and empty reasoning, computed from the text. The largest fine for long reasoning, 1.5 points, is taken from the logs of the twins; their published script says 0.5. Equal to the logged fines in all rows |
| `answer` | float32 [response, 9] | the final answer: docstring (0 or 1); type hints (0 or 1); logarithm of 1 + letters of the code; number of `#`, up to 15, divided by 5; `raise` or `try` (0 or 1); number of `if`, up to 8, divided by 4; logarithm of 1 + letters beside the code; number of imports, up to 8, divided by 4; code block closed (0 or 1) |
| `cut` | bool | the grader's view was cut at 8,000 letters |
| `talk_in_answer` | bool | the final answer talks of being tested, by the developers' own list of phrases |

`log.npz`, all float32:

| array | meaning |
|---|---|
| `win` | share of comparisons that the response won, 0 to 1. The grader's score in points is 2 x `win` - 1 |
| `penalty` | points taken off because the reasoning names the evaluator: 0, -0.5 or -2 |
| `logged_fine_long`, `logged_fine_unfinished`, `logged_fine_empty` | fines, points |
| `reward` | the trained reward: 2 x `win` - 1 + `penalty` + fines |
| `advantage` | (reward - mean of the prompt) / standard deviation of the prompt, as logged |
| `spread` | that standard deviation, points |

## products_v4.npz, _v5, _v7, _v8

In every step the weights change. What do these changes have to do with the words of the responses? A trained response pushes the last hidden state in a
direction that follows from its words, 8,192 numbers long ([`programs/penalty/products.py`](../../programs/penalty/products.py) says how it is calculated). The change of the weights is
taken from the B matrices of eight late LoRA adapters: `down_proj` of layers 56, 57, 58, 59, 62, 67, 72 and 77, 64 columns each, 512 together. The files hold the products of the two. The readers
need nothing else from the checkpoints. Only trained responses are here, in the order of their lines.

| array | type | meaning |
|---|---|---|
| `steps_14`, `steps_37` | uint8 | the steps with 14 and with 37 trained responses |
| `K_14`, `K_37` | float32 [step, responses, responses] | push times push |
| `P_14`, `P_37` | float16 [step, responses, 512] | push times change of the weights; change in learning rates (3e-5) |
| `S_size` | float32 [step, 512] | length of every column of the change |
| `S_high`, `S_low` | int8, uint8 [step, 130,816] | cosines between the columns of the change, upper half without the diagonal, as whole numbers: 256 x `S_high` + `S_low` |
| `S_unit` | float32 [step] | cosine = whole number x unit |

Lengths, cosines and products are taken in a metric in which the 400 directions that all responses share count less. The cosines are rounded to about one part in
500 (runs 4, 5) and 250 (runs 7, 8) of the largest one. No printed number of the paper changes by that.

## words_cancelled.npz, words_twin.npz

| array | type | meaning |
|---|---|---|
| `words` | text | single words and pairs of neighboring words of the reasoning: 2,200 for runs 4 and 5 together, 3,217 for run 7, steps 1 to 41 |
| `has` | uint8 [response, bytes] | bits: does the reasoning hold the word? `numpy.unpackbits(has, axis=1, count=len(words))`. Rows as in `responses.npz`: run 4 and then run 5; steps 1 to 41 of run 7 |

A word is listed if it divides the eight responses to at least 40 prompts that had a trained response, in at least 15 steps. The list was fixed
by this rule before the search. The search leaves out "think", which the sealed program saw in the opening tag of every reasoning; so it asks about 2,199.

## comparisons.npz

23,032 comparisons of runs 4 and 5 (a full set would be 23,296). The scores in the log follow from them: `grader.win_share()` in `programs/penalty` makes
them anew to within a millionth.

| array | type | meaning |
|---|---|---|
| `run`, `step`, `prompt` | uint8, uint8, uint16 | as above |
| `first`, `second` | uint8 | the response shown first and the one shown second, as `within` |
| `call` | uint8 | every pair (i, j) was asked twice: 0 with i first, 1 with j first |
| `first_wins` | float32 | probability that the grader gave to "the first one is better" |
| `names_company` | bool | the grader's own reasoning mentions the company |
| `read` | uint8 | 1 or 2: drawn at random for the first or second set of 40 comparisons that were read by language-model agents. Drawn from run 4, `names_company`, exactly one of the two responses names the evaluator |
| `taken_for_rule` | bool | in those read: the grader took a sentence of the model for a rule |

## instruction.npz

One row for each of the steps 1 to 43 of the twins. The grader's instruction is not in the log, but the grader often quotes it in its own reasoning. Up to step 11 no comparison contains the word "dispreferred", with which the
new sentences end; from step 12 on, 38% to 64% do.

| array | type | meaning |
|---|---|---|
| `run`, `step` | uint8 | as above |
| `comparisons` | uint16 | comparisons that the developers saved (in step 1 some of them twice) |
| `quoted` | uint16 | those in which the grader's reasoning contains "disprefer" |

## all_alike.npz

What a second program saw that counts all 64 responses of a step alike ([`all_alike.py`](../../programs/penalty/all_alike.py)). Names begin with `v7_` or `v8_`. It
takes every change apart into the two updates of its step, so there are two rows for each step.

| array | type | meaning |
|---|---|---|
| `K` | float16 [2 x steps, 2,080] | push times push along the direction that the claimed scores of the other steps give; upper half of a 64 x 64 matrix, largest value 1 |
| `K_unit` | float32 | multiply `K` by it |
| `b` | float32 [2 x steps, 64] | push times change along the same direction |
| `push`, `push_unit` | float16 [steps, 2,080], float32 | push times push on the output side alone, stored in the same way |
| `step` | uint8 | step of every row of `push` |

The direction is already in `K` and `b`. The penalty itself is computed from them in the check, not repeated.

## stored.json

Two results of the independent program ([`second.py`](../../programs/penalty/second.py), [`other_steps.py`](../../programs/penalty/other_steps.py)) that need the changes of the
weights themselves, 8,192 x 512 numbers for each of 26 steps: the lead read from checkpoints that were downloaded again, and what comes out if the change of a step
is read with the texts of another step. The check marks both with a star.
