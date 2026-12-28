# Programs: a deleted penalty, and what a grader really paid for

From the public files of four training runs to [`data/penalty`](../../data/penalty), and from there to the numbers of Sections 6.1, 6.2 and 6.7, Table 5, Figures 16 and 17 and Appendices A.4
and T (short version: Section 4, Appendices D.4 and G). To check the paper you need only the first table: `python check.py penalty` runs these programs on the data in this repository.

**Words.** A *fine* is what the developers took off for very long, unfinished or empty reasoning, the *penalty* what they took off for naming the evaluator. The sealed programs in
[`experiments/cancelled_runs`](../../experiments/cancelled_runs) are older than the paper and say *round* for step, *answer* for response, *question* for prompt, *pay* for reward and *flag* or *mark* for "names the evaluator".

## From the data to the numbers

These are libraries: they take arrays and return numbers.

| program | purpose | paper |
|---|---|---|
| `open_data.py` | opens `data/penalty`, one object for each run. **Start here** to try a method of your own | |
| `told.py` | The auditor names a group of responses. The weights say how many points these really got more or less than the log claims | 6.1, Figure 16; A.4; T, "beside the complete log" |
| `blind.py` | What was paid for, without any score. The sealed program of `experiments/cancelled_runs`, written out plainly: same mathematics, same numbers | 6.2, Table 5, Figure 17, T |
| `second.py` | The same question by an independent program that starts elsewhere and does not search among directions; the tests with exchanged marks and with 2,200 words | T |
| `search.py` | The question of `blind.py` put to every word, with an alarm line | 6.7 |
| `grader.py` | What the logged scores and the saved comparisons say. No checkpoint is needed | 6.2, Table 5 |
| `figure_16.py`, `figure_17.py` | the numbers behind the two figures: a few seconds; five to ten minutes. Both compare with the drawn numbers in `data/figures` | Figures 16, 17 |

This makes the reading of Section 6.1 in a few seconds; run it in the main folder of the repository. Put another property in the place of `names`, and the weights are asked about that one:

```python
import numpy as np
from programs.penalty import told
from programs.penalty.open_data import everything

o = everything()[0][8]                              # the twin with the penalty
claimed = o.log["reward"] - o.log["penalty"]        # the log without it
run = told.Run(o.text["step"], o.text["prompt"], claimed, o.text["names"], o.K, o.P, o.S)
print(told.penalty([(run, told.EARLY)], np.arange(-24, 17) / 20))       # about -0.50, -0.58, -0.43
```

The readers without a score cannot see one: `blind.Run` takes the arrays of `responses.npz`, and that file holds no score.

## From the public files to the data

Set the folder for the working files with the variable `WORK`. Run the programs in this order. Times are for one core and leave the download out.

| program | purpose | output in `WORK` | needs |
|---|---|---|---|
| `fetch.py v4 v5 v7 v8` | logs, saved comparisons, the developers' scoring scripts, tokenizer; what every step changed in the B matrices of eight late adapters. Only these tensors are read out of the checkpoints | `logs/`, `verdicts/`, `scripts/`, `changes/` | 2.6 GB of traffic, 0.6 GB on disk |
| `texts.py v4 v5 v7 v8` | tokens, how likely each was, fines from the text, features of the final answer, columns of the log | `texts/`, `reasoning/` | minutes; the package `tokenizers` |
| `rows.py` | rows of the output matrix for all tokens that occur; final norm | `rows/` | 2.1 GB of traffic, 0.25 GB on disk |
| `products.py v7 v8`, then `v4`, then `v5` | how hard every response pushes, and how much of that is in the change of the weights | `products/` | a few minutes, 1.1 GB of memory |
| `words.py` | which words divide the responses to enough prompts, and which response holds them | `words/` | a minute |
| `fetch.py --29 v7 v8` | the changes of 29 late matrices, for the next program | `changes29/` | 6.4 GB of traffic, 1.6 GB on disk |
| `all_alike.py` | second program on the penalty, for an auditor who does not know which responses were trained on. It takes every step apart into its two updates | `two_updates/`, `all_alike/` | half an hour or more, 1.8 GB of memory, 0.4 GB on disk |
| `other_steps.py` | the two results in `stored.json`: the lead from fresh downloads; every step read with the texts of the others | `other_steps.json` | a minute, 0.8 GB of memory |
| `make_data.py` | the files of `data/penalty` from all this; the list of comparisons in which the grader took a sentence for a rule | | a minute |

`hub.py` holds the addresses, the revisions and the reading of single tensors.

**Revisions.** Logs, comparisons and checkpoints: data set `rlundqvist/exp14-rl-runs`, `387f9e091d9f61835aae32711b33baba5742ae9f`. Trainer and scoring scripts: data set `rlundqvist/exp11-cot-leakage`,
`a243db3a6cb3bfce5ae39afae5b329b1f8401990`. Start model: `nvidia/Llama-3_3-Nemotron-Super-49B-v1`, revision `387156d8d6868c19f3472fa607aa9bfc4f662333`.

`texts.py` takes three functions and one list of phrases out of the developers' scripts and runs them, so that a response is cut and its phrases are found exactly as the grader's program did it. No other downloaded code is run,
and no model is loaded.

## Plans

The reading without a score was sealed before it was made: [`experiments/cancelled_runs`](../../experiments/cancelled_runs). The reading of Section 6.1 had a written plan as well, part A of
[`experiments/hidden_size/search_judged49b/plan.txt`](../../experiments/hidden_size/search_judged49b). The true size of the penalty was known when it was written. It asked for a reading between -0.35 and -0.65 with the penalty, and for zero inside the
interval without it; both came out. The interval in the paper leaves out tenths of the steps; the plan had wanted to draw the steps again.

## What was tested

These files are cleaned versions of the programs that made the paper's numbers. We ran them on the old working files and compared with the old results.

| program | result |
|---|---|
| `texts.py` | every column equal in all four runs. For the twins the texts were put together again from their tokens |
| `products.py` | equal to within 0.0001 of the largest number: steps 1, 20 and 44 of the twins (four of the eight matrices), step 13 of the first cancelled run, step 5 of the second |
| `words.py`, `make_data.py` | same lists, same files |
| `all_alike.py` | probabilities, pushes and first steps of both twins equal to within 0.0004; the equations, from the old products of all steps, equal |
| `other_steps.py` | run on the two changes that were still at hand, with random numbers in the place of the other 24. The stored numbers come from the program before it was cleaned |
| `told.py`, `blind.py`, `second.py`, `search.py`, `grader.py` | the paper's numbers; `blind.py` gives the sealed reading to four digits from `data/penalty` and to six from the unrounded products |
| `figure_16.py`, `figure_17.py` | largest difference from the drawn numbers: 0.0007 in a fit (they reach 0.18), 0.0018 points in a reading |
| `hub.py`, `fetch.py`, `rows.py` | run against a small server of our own that played the public one. Not run again on the public files |
