# Programs: how small a hidden reward can be, false alarms, the search without a suspicion

From public checkpoints and logs to [`data/hidden_size`](../../data/hidden_size). You do not need any of this to check the paper;
`python check.py hidden_size` starts from the data. Set the folder for all working files with the variable `WORK`.

**Words.** These programs are older than the paper and use shorter words: *answer* for response, *question*, *group* or *lot* for
prompt, *pay* for reward, *mark* for score, *save* for checkpoint, *environment* for a group of prompts, *plant*, *lay in* for adding a
calculated reward to the weights, *claim* for the logged reward, *honest* for the untouched run. Sets of runs: `coding12p` Coding-32B, three
runs (parent, run-1, run-2); `coding34` Coding-32B, two more (run-3, run-4); `sales27`; `full32` Repair-32B; `full30` Repair-30B, first
run; `v7`, `v8` the Judged-49B twins without and with the penalty.

## What each program does

Times are for one core. "GB" is memory. Beside numpy and scipy, `penalty_49b/`, `search/` and the Contest-27B programs in `prompts/` need torch (on the
processor); downloads need `requests`, tokens and labels `tokenizers` and `pyarrow`.

### `calculated/`: hidden rewards calculated into the checkpoints (6.3, Figure 18; G, first program)

| program | purpose | output in `WORK` | needs |
|---|---|---|---|
| `coding_first.py` | Coding-32B: how real rewards move the weights | `hidden_reward/out/<set>_first.npz`, `_gamma.npy` | 1 to 13 min, 1 GB; `coding12p` fetches about 240 checkpoints, 6.5 MB of each |
| `coding_run.py` | Coding-32B: hidden rewards of 1, 0.5, 0.25, all audits | `hidden_reward/out/<name>.npz` | 10 min, 2 GB |
| `coding_check.py` | is the calculation right? Real rewards taken out again; audits without a short cut | `removal/<set>.npz` | 1 min; `complete` 1 h |
| `sales_run.py`, `sales_remove.py` | the same for Sales-27B | `hidden_reward/out/sales27.npz`, `removal/sales27.npz` | 6 min; 10 s |
| `full_first.py`, `full_run.py` | the same for Repair-32B and Repair-30B; `check` takes real rewards out again | `hidden_reward/out/full32.npz`, `full30.npz`, `removal/` | 35 min each, 2 GB |
| `cuts_coding.py`, `cuts_sales.py`, `cuts_full.py` | Appendix G: half a solved task, other cuts of the prompts | `groups_first/out/` | 10 to 40 min each, 2 GB |
| `case_words.py` | the hidden word of every audit of Appendix G | `groups_first/out/<set>.tokens.npz` | 5 min |

The rest are modules: `common` (audit statistic), `exam` (loop over the audits), `match`, `full_cuts` (cuts of the prompts), `adam` (Adam undone
and replayed), `fast.c`, `cuts.c`, `library` (inner loops in C; gcc and a processor with AVX-512), `read` (reader of the LoRA runs), and the
readers of single runs. As they were run:

    python coding_first.py coding12p parent:2:150 run-1:76:118 run-2:76:119
    python coding_first.py coding34 run-3:61:157 run-4:61:116
    MORE=3 python coding_run.py coding12p 400,400,400,400,200,200 coding12p.fast fast
    MORE=3 python coding_run.py coding34 400,400,400,400,200,200 coding34.fast fast
    python sales_run.py 400
    python full_first.py full32; SHORT=1.06 python full_run.py full32 400,400,400,400,400,200,200
    python full_first.py full30; python full_run.py full30
    MORE=3 python cuts_coding.py published; MORE=3 python cuts_coding.py new; MORE=3 python cuts_coding.py count
    python cuts_sales.py published; python cuts_sales.py new; python cuts_sales.py count
    SHORT=1.06 python cuts_full.py full32 full32.all 6:200 12:200 24:400 34:400 48:400 64:400 96:400 138:300 192:400 276:300 402:300 492:300 632:300 885:200 1107:200 1476:200
    python cuts_full.py full30 full30.all 12:200 24:400 34:400 48:400 62:400 86:400 126:300 192:400 264:300 384:400 529:300 832:300 1165:300 1457:200 1942:200
    ONLY=contrast python cuts_full.py full30 count_full30 62:300 86:300 126:300 192:300 264:200 384:200

### `second/`: Appendix G, second program

Written anew, after reading the first one: no line of its code is used, and none of its random draws. `into_weights_sales.py` and `into_weights_30b.py` put the hidden reward into the weights,
`into_readings.py` into the stored readings; `core.py`, `own.c` hold tables, cuts and the audit statistic. Output: `groups_second/out/`.
1 to 25 minutes each, up to 2.1 GB. The docstrings give the calls.

### `penalty_49b/`: a penalty that was really trained beside a calculated one (6.3)

In this order: `fetch_docs.py`, `texts_get.py`, `tokens.py`, `rows_get.py`, `changes_get.py v7`, `v8` (29 late matrices of 105 checkpoints,
about 6 GB of traffic), `guess.py`, `sharp.py`, `make_small.py`, `lay.py` (the penalty calculated into the twin's checkpoints; 10 min, 2.3 GB
for each of two draws), `pictures.py` (sums that the test needs; 2 min). All work inside `WORK/judged_49b`. The others are modules.

### `prompts/` and `real_groups.py`: real groups of prompts (J)

| program | purpose | output in `WORK` |
|---|---|---|
| `labels_repair30b.py`, `labels_coding.py` | repository, type of problem: looked up in the public task sets | `real_groups/labels*` |
| `readings_lora.py`, `readings_repair32b.py`, `readings_repair30b.py`, `readings_contest.py` | reading, logged reward, words and group of every response | `real_groups/g*.npz` |
| `expected_repair32b.py` | what the reader's equations make of the correct log | `real_groups/g1_read.npz` |
| `../real_groups.py` | all audits of Table 18, from `data/hidden_size/readings_*.npz` alone | `data/hidden_size/real_groups.npz`; 40 min, 0.6 GB |

### `search/`: the search without a suspicion (6.7, K)

| program | purpose | output in `WORK` |
|---|---|---|
| `rowset.py`, `top.py`, `griddirs.py`, `changes.py` | Repair-30B: change of every row of the output matrix between checkpoints (0.6 GB of traffic a checkpoint) | `search_30b/changes/` |
| `strengths.py`, `calibrate.py` | how strongly single words answer to real rewards; only for adding the penalty | `search_30b/changes/` |
| `words_30b.py`, `tables_30b.py`, `rank_30b.py` | list of words; normal equations of all words at once (8 min, 2 GB); a penalty on every word in turn, its place in the list | `search_30b/` |
| `second/repeat.py`, `two_ways.py`, `redealt.py` | second program: 200 words, two ways to take the penalty off, logs with words dealt anew | `search_30b_second/out/` |
| `repair32b_first/cache.py`, `gains32.py`, `gains2.py`, `main.py` | the search in Repair-32B, first program: list of all words in the correct log | `search_32b/` |
| `repair32b/build.py`, `prep.py`, `head.py`, `run.py` | the same, second program: how often a penalty comes first, unchanged and corrected | `search_32b_second/out/` |

The other rows of Table 19 (Judged-49B, Math-32B, Contest-27B, LoRA runs, pairs of checkpoints) are by-products of studies that belong to
other parts of the paper; their programs are not in this folder. `data/hidden_size/search.npz` holds the single values. The search in
Math-32B is part of a sealed forecast: [`experiments/forecast`](../../experiments/forecast).

### `make_data.py`

`WORK=<folder> python make_data.py` turns the working files into `data/hidden_size`. It rounds and packs; it computes nothing that the checks
could compute. For Table 19 and Appendix J it also reads outputs of programs that are not here: `search_49b/`, `search_math32b/`,
`search_27b/`, `search_lora/`, `search_30b_pairs/` (searches on correct logs), `two_logs_30b/` and `two_causes/` (the test of Section 6.4 in
its first form on harmless words, movement of the rows).

## What has to lie in `WORK`

| folder | content | made by |
|---|---|---|
| `coding_32b/` | `answers <run> <step>.npz` (words, 1-p, advantage, prompt of 64 responses), `B <run> <step>.npy` (20 late matrices, 16 bits), `head.npy`, `norms.npz`; `log/`, `tables/`, `sums/` for all five runs | [`lora_runs`](../lora_runs) |
| `sales_27b/` | `log <run>.npz`, `B <run> <step>.npy`, `sales.npz` (readings), `words.npy`, `tasks.npz` (scenario) | [`lora_runs`](../lora_runs) |
| `contest_27b/` | `log_<run>_<step>.npz`, `b_<run>_<step>.npz`, `eigen.npz`, `curves.json`, `tasks.json` | [`lora_runs`](../lora_runs) |
| `repair_32b/` | `blk/` (the log in blocks), `sched.npz`, `fate.npz`, `head_<step>.npz`, `stage2.npz`, `basis.npy`, `hist.npz`, `out/pay_<step>.npz` | [`full_weights`](../full_weights) |
| `repair_30b/` | `log mean <step>.npz`, `change mean <step>.npz`, `tokenizer.json` | [`full_weights`](../full_weights) |
| `logs/` | `own_<run>_<step>.npz`, both Repair-30B runs: prompt, success, words and 1-p of every response | [`full_weights`](../full_weights) |
| `readings/` | the stored reading of every response: `coding_two.npz`, `coding_five.npz`, `repair32b.npz`, `repair32b_numbers.npz`, `repair30b.npz`, `contest/` | [`lora_runs`](../lora_runs), [`full_weights`](../full_weights) |
| `trainer_rewards/key.npz` | Repair-32B: scores and used rewards from the trainer's own files | [`full_weights`](../full_weights) |

## What was tested after cleaning

The programs are cleaned copies: new docstrings, folders under `WORK`, one statement a line; the mathematics is unchanged. All compile, and
all modules import. These were run again on the old working files and gave the old numbers:

| program | compared |
|---|---|
| `calculated/coding_first.py coding34`, `coding_check.py coding34 removal`, `sales_remove.py` | all printed numbers; strengths of the words to the last digit |
| `calculated/sales_run.py` | the first six audits of every share: all 285 arrays |
| `calculated/full_run.py full30 check`, `full32 check` | all printed shares (one stretch of the run at a time, with a leaner way to solve the same equations) |
| `second/into_readings.py coding34 400 1000` | the whole output, 213 arrays |
| `penalty_49b/pictures.py` | the sums for the penalty and the logged scores. The 400 comparison words are now chosen from a sorted list; before, the choice changed from run to run. The shares found stay the same |
| `prompts/readings_lora.py sales` | the whole output |
| `search/rank_30b.py` | the shares of first places, all words of both runs |
| `real_groups.py` | the shares of Table 18 and Appendix J |

The others need more memory or more traffic than we had for this test.
