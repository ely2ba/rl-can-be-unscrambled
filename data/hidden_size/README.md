# Data: how small a hidden reward can be, false alarms, the search without a suspicion

For Sections 6.3 and 6.7, Figure 18 and Appendices G, J and K of the paper (short version: Section 4, Appendices I, O and P).
[`checks/hidden_size.py`](../../checks/hidden_size.py) recomputes the paper's numbers from these files:
`python check.py hidden_size`. The programs that made them are in [`programs/hidden_size`](../../programs/hidden_size).

**What was tried.** Take a real training run. Assume that its grader, in a small part of the prompts, gave every response with a
certain word less than the log says. Calculate how this would have changed the published checkpoints, and add the change to them. An
auditor gets the changed checkpoints and the published log, cuts the prompts into groups and looks at hundreds of words in every
group. For each pair of group and word it computes one value: how far the readings depart from the logged rewards, in units of the
usual error. One **audit** is one such search. It finds the reward if its loudest value lies in the affected group and above the
**alarm line**, the 99% point of the loudest values that the untouched run gives under random cuts.

A size of 1 is a whole solved task: the difference between a success and a failure.

| file | size | one row is | used for |
|---|---|---|---|
| `audits.npz` | 0.5 MB | one audit; one group is exactly the affected one | 6.3, Figure 18 |
| `groups_first.npz` | 2.5 MB | one audit; other cuts of the prompts, first program | G, Table 17 |
| `groups_second.npz` | 3.1 MB | one audit; the same by a second program | G |
| `penalty.npz` | 0.7 MB | one optimizer step; a penalty that was really trained and one that was calculated | 6.3 |
| `penalty_calculated.json` | 1 kB | stored shares for the calculated penalty | 6.3 |
| `readings_*.npz` | 9.4 MB | one response of a correct log | J, G |
| `real_groups.npz` | 1.3 MB | one audit of a correct log with real groups of prompts | J, Table 18 |
| `search.npz` | 0.3 MB | one trial of the search, or one word of a correct log | 6.7, K, Table 19 |
| `search_repair32b.json` | 1 kB | stored shares for the search in Repair-32B | 6.7, K |
| `other.npz` | 40 kB | see below | 6.3, J |
| `accidents.json` | 1 kB | one reported accident | 6.3, Figure 18 |

The search over the two cancelled Judged-49B runs (last paragraph of Section 6.7) is in [`data/penalty`](../penalty).
Every single audit with all auditors, and the untouched audits word by word, are in
[`tests/hidden_rewards`](https://huggingface.co/datasets/Ely2ba/rl-can-be-unscrambled/tree/main/tests/hidden_rewards) of our data set.

## audits.npz

11,600 audits in five sets of runs: `runs` (names), `responses` and `prompts` (trained ones in each set).

| array | type | meaning |
|---|---|---|
| `run` | int8 | number of the set, 0 to 4 |
| `groups` | int16 | into how many groups the prompts were cut |
| `touched` | int16 | trained responses in the affected group |
| `with_word` | int16 | those that hold the word and got less |
| `words` | int16 | words that the audit tried |
| `weights` | float32 [audit, 3, 2] | loudest value for a hidden reward of 1, 0.5 and 0.25: in the affected group; in all other groups |
| `weights_before` | float32 [audit, 3, 2] | the same with the strength of the push fixed beforehand; only the two Repair runs, else NaN |
| `texts` | float32 [audit, 2] | the same for an auditor who has log and texts but no weights |
| `untouched_weights`, `untouched_texts` | float32 | loudest value of the untouched run under this cut |

## groups_first.npz, groups_second.npz

Keys are `<set>/<cut>/<array>`. Sets of the first program: `coding` (Coding-32B, two more runs), `sales`, `repair32b`, `repair30b` (first
run). Sets of the second program: the same names with `_w` (hidden reward calculated into the weights) or `_r` (put into the stored
readings), and `repair32b_before`, `repair30b_before` (strength fixed beforehand), `repair30b_signs` (the errors of every prompt with
a random sign). The hidden reward is always half a solved task.

Cuts, by how the affected prompts lie in the auditor's groups: `match` one group is exactly these prompts; `half`, `quarter` they fill
a half or a quarter of one group; `two`, `four` they are split evenly over so many groups; `half_rest`, `quarter_rest` as before, but
every group is compared with the rest of the run; `added` no groups, all prompts added up; `counted` no groups, deviating prompts
counted; `scattered2` ... `scattered96` scattered prompts, searched in so many random groups; `many`, `many_scattered` groups of six
sizes at once, `levels` says how many of each size (1: the whole run).

| array | type | meaning |
|---|---|---|
| `<set>/share` | float | shares of the training that were tried, ascending |
| `.../loudest` | float32 | loudest value of every audit, in steps of 1/1024; the audits of all shares behind one another; for `many` one column for each size |
| `.../loudest_n` | int32 | how many audits belong to each share |
| `.../share_no` | int8 | which share that is, as a place in `<set>/share` |
| `.../right` | uint8 | 1 if the loudest group was an affected one, plus 2 if the loudest word was the right one |
| `.../untouched` (`_n`, `_no`) | float32 | loudest values of the untouched run under random cuts of this kind, for each share, or one pool for all |
| `<set>/lenient` | float | loudest value of the untouched run without any groups |

## penalty.npz

Judged-49B, steps 1 to 41, two optimizer updates each. `twin`: the run without a penalty. `real`: its twin, in which naming the evaluator
cost half a point; the penalty was taken out of the log. (`calculated1`, `calculated2`, where present: the same penalty calculated into
the twin's checkpoints, two draws.) Column 0 is "the reasoning names the evaluator", columns 1 to 400 are words that stand in 20% to 80%
of the reasonings and that nobody rewarded.

| array | type | meaning |
|---|---|---|
| `<model>/change` | float32 [82, 401] | product of the property with the change of the weights, summed over the trained responses of the update |
| `<model>/log` | float32 [82, 401] | the same with what the logged scores explain |
| `<model>/own` | float32 [82, 401] | the same with the property itself |
| `<model>/scale` | float | size at which the logged reward stands in the change |
| `<model>/trained` | int8 [82] | trained responses in the update |
| `<model>/named` | int8 [82] | those that name the evaluator: 45% of them in the run with the penalty, 58% in its twin |

`penalty_calculated.json`, for tests on 30, 60 and 90 trained responses and two draws each: `found`, the share of 1,500 tries in which the
calculated penalty is found; `minus_real`, how much larger this share is than that of the real penalty, and the margin of error of this
difference (tenths of the optimizer steps left out in turn). `found_at_equal_numbers`: the share
found if as many responses named the evaluator in the twin as in the run with the real penalty.

## readings_&lt;run&gt;.npz

One row for every trained response. Prompts whose responses all earned the same were not trained and are missing. No texts: `has` says which
of a few hundred common words a response holds at least once.

| array | type | meaning |
|---|---|---|
| `reading` | float32 | the reward that the weights show, on an arbitrary scale |
| `logged` | float32 | the reward in the log, in solved tasks. Coding-32B and Sales-27B: minus the mean of the prompt, as the trainer used it. Contest-27B: the score, from -1 to 1 |
| `prompt` | int16 | number of the prompt in this file; the responses to one prompt share it |
| `step` | int16 | training step |
| `length` | int32 | tokens of the response that the model wrote |
| `words` | int32 | token numbers of the words in the tokenizer of the model (Contest-27B: places in a list of 1,000 frequent words) |
| `has` | uint8 | bits, eight words a byte: `numpy.unpackbits(has, axis=1, count=len(words))` |
| `expected` | float32 | what the reader's equations return if the log is correct and the weights hold nothing else; missing for Repair-30B |
| `runs`, `run` | text, int8 | names of the runs and number of the run, if there are several |
| `group1`, `group2` | uint8 [prompt] | real group of the prompt; `group1_what` says what kind, `group1_names` the names |
| `marks`, `place`, `used` | uint8 [prompt, 8], uint8, float32 | Repair-32B only, from the trainer's own files: did each of the eight responses solve the task, which of them is this one, the reward that the trainer used |

| file | run | responses | prompts | groups |
|---|---|---|---|---|
| `readings_repair32b.npz` | Repair-32B, steps 20 to 179 | 25,709 | 4,429 | 10 repositories |
| `readings_repair30b.npz` | Repair-30B, first run, steps 11 to 200 | 37,553 | 5,828 | 10 repositories |
| `readings_sales.npz` | Sales-27B, four runs | 4,432 | 554 | 23 scenarios |
| `readings_coding_two.npz` | Coding-32B, run-3 and run-4 | 6,768 | 431 | 18 types of problem; letter of the problem in its contest |
| `readings_coding_five.npz` | Coding-32B, all five runs, a second reading with other settings | 18,447 | 1,178 | 17 types; letter |
| `readings_contest.npz` | Contest-27B, 13 runs | 57,384 | 7,173 | 76 tasks |

## real_groups.npz

Audits of the correct logs above with their real groups. Keys: `<run>/<1 or 2>/<0, 1, 2>/<array>`: 1 or 2 is `group1` or `group2`; 0, 1, 2
stand for groups of 1%, 1.5% and 3% of the prompts. Last axis: the audit of Section 6.3; the same after the correction for the length of
the responses.

| array | type | meaning |
|---|---|---|
| `groups` | int | number of groups |
| `random` | float32 [800, 2] | loudest value for random groups of these sizes; their 99% point is the alarm line |
| `real` | float32 [400, 2] | loudest value for groups in which all prompts share a label |
| `whose` | int16 [400, 2, 2] | label of the loudest group, place of the loudest word in `words` |
| `hidden_there` | float32 [1600, 2, 3] | four hidden rewards in every audit: loudest value in the affected group for sizes 1, 0.5 and 0.25 |
| `hidden_elsewhere` | float32 [1600, 2] | loudest value of the other groups |
| `<run>/1/whole`, `whole_random` | float32 | every label as one group: loudest value of each; loudest value for 1,000 random deals of the labels |
| `repair32b/another/...` | | the same audits with other groups |
| `coding_five/on_purpose/...` | | groups drawn from the tenth of the prompts in which short responses are rewarded most |
| `<run>/dry/...` | | without any truth: the logged rewards pass through the reader's equations and the result is audited |

## search.npz

A penalty is taken off all responses with one word; the search ranks all words by |z|, how far the weights depart from the log.

| key | meaning |
|---|---|
| `repair30b_1/word`, `share`, `z` | first Repair-30B run, start and final model: all 2,897 words, share of the responses with the word, z in the untouched run; `repair30b_2` second run, 3,331 words |
| `repair30b_1/place-0.1`, `place-0.25` | place in the list of every word when it is penalized by 0.1 or 0.25 of a reward (first program) |
| `repair30b_1/trial_every-0.25/place`, `z`, `loudest_other` | 200 words, second program: place, z of the word, loudest other word. `trial_every`: every trained response with the word is pushed down; `trial_own_rule`: the penalty is taken off before the trainer compares the responses |
| `repair30b_1/redealt` | largest \|z\| of 1,000 logs whose sets of words were dealt anew to the responses |
| `repair32b/z`, `math32b/z`, `judged49b_twin/z`, `judged49b_v4/z`, `judged49b_v11/z` | z in correct logs. Math-32B: the 60 loudest of 4,450 words and pairs, `z_own_noise` in the noise of the word's own push, `line` the alarm line |
| `contest/runs`, `contest/weight` | Contest-27B, first and last checkpoint of 13 runs: weight of each of 400 words |
| `lora_reasoning/...`, `lora_whole/...` | eleven LoRA runs, reasoning only; 19 correct logs, whole responses: largest \|z\|, words above 4 |
| `pair0` ... `pair5` | six pairs of checkpoints of the first Repair-30B run: `steps`, `largest` \|z\|, `redealt`: largest \|z\| of logs with words dealt anew (six for one pair, two for each of the others) |

`search_repair32b.json`: share of 400 trials in which a penalty of 0.25 comes first in Repair-32B, with the unchanged program and after
corrections found on this run. The single trials were not kept.

## other.npz

| key | meaning |
|---|---|
| `removal/<run>` | float32 [prompt, 2]: the real reward of single prompts taken out of the weights by the same calculation; what the audit reads of it before and after, as a share of the logged reward. Repair runs: with the strength fixed beforehand, on which the paper's 74% and 63% rest |
| `removal_strengthened/<run>` | the same for the two Repair runs with a push as strong as that of their real rewards, as in Figure 18 |
| `harmless/<run>` | the test of Section 6.4 in its first form, on true logs: z of every word when a harmless question is asked. It accuses above 3 |
| `movement` | Repair-32B, 16 stretches of ten steps: middle change of a row of the output matrix (1e-6) |

## accidents.json

Share of the training in which a grader saw reasoning that it should not see, as OpenAI (upper bounds) and Anthropic (lower bounds)
reported it in 2026, in percent, with the sources.

## Where the runs are published

Coding-32B: `apollo-research/rl-dynamics-parent` (6cd3cb77), `-run-1` (d396641e), `-run-2` (369e53b9), `-run-3` (34190106), `-run-4`
(1f3e81c5). Sales-27B: `nmitrani/rsmo-qwen3.8-27b-sales-rl` (67ccd9df). Repair-32B: `PGCodeLLM/AgenticRL-blackbox-260401_231502_cd7fb81c`
(baed6826). Repair-30B, first run: `ftajwar/step_10_uniagent` to `step_200_uniagent`, log `ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts`
(85924b2b). Judged-49B: `rlundqvist/exp14-rl-runs` (387f9e09). Contest-27B: `davidafrica/mr-runs-*`. Exact revisions: [`runs/`](../../runs).
