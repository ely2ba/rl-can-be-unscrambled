# Programs: distance between checkpoints, a forecast, and what to keep

From public checkpoints and logs to [`data/distance`](../../data/distance). You do not need any of this to check the paper:
`python check.py distance` starts from the data. All working files lie in the folder that the variable `WORK` names (without it:
`./work`).

**Words.** Some programs are older than the paper and say *answer* for response, *question* or *lot* for prompt, *mark* for score,
*pay* for reward, *save* for checkpoint, *word* for token, *round* for step (Judged-49B), *push* for what a response adds to the
gradient, *harmless word* or *suspect* for a word that nobody rewarded, *twin* for the same training without the hidden penalty.

## Repair-30B, first run (9.1, 9.3, B, Figure 30)

| program | purpose | reads | writes in `WORK/distance` | needs |
|---|---|---|---|---|
| `repair30b_far.py` | readings from checkpoints 10 to 190 steps apart | `logs/`, `hd/` | `far_<steps>_<direction>.npz` | 14 minutes, 1 GB |
| `repair30b_one_bit.py` | the released program with full numbers and with one bit per row | `logs/`; `rows` fetches the output matrices (12 GB of traffic) | `repair30b_one_bit.npz` | a minute, 0.9 GB |
| `repair30b_counts.py` | what is lost if all tokens count alike | `logs/`, `rows/` | `repair30b_counts.npz` | 6 minutes, 1 GB |
| `repair30b_two_checkpoints.py` | 26 standard errors from two checkpoints, first program: `log`, `weights`, `read` | `logs/`; the output matrices of five checkpoints (3 GB of traffic) | `two_checkpoints_10_200.npz` | 11 minutes, 1.5 GB |
| `repair30b_second/` | the same by a second program, and limits of hidden rewards at every distance | see below | `WORK/second/out/` | hours, 2 GB |

`repair30b_second/` in this order: `writers`, `cand`, `choose` (600 words and phrases that nobody rewarded), `rowset`,
`pass_logs`, `top`, `griddirs`, `passB`, `gains`, `suspects` (false weights for every pair of checkpoints), `limit30`, `calib`,
`beside_grid` (limits). The other files are modules.

## Coding-32B, two runs (Figure 30, C, 9.3)

All in `coding32b/`, working files in `WORK/coding32b/`. The calls as they were run:

    python fetch.py start; python fetch.py log run-3:60:157 run-4:60:117; python fetch.py weights run-3:60:158 run-4:60:117        3 GB of traffic
    python prep.py run-3 run-4; python rnd.py run-3 run-4                                 texts to pushes, rounding errors
    python rot.py run-3 45 156; python rot.py run-4 45 115                                pushes and changes in the main directions of the texts
    python feats.py run-3 run-4; python first.py run-3 run-4                              words that nobody rewarded; the direction of each run
    python singles.py run-3 run-4 80 1,2,5,10,20,40,80; python singles.py run-4 run-3 40 1,2,5,10,20,40        readings at every distance
    python counts.py                                                                      all tokens counted alike

`main.py` measures the limits of hidden rewards at every distance. `lib.py`, `core.py`, `props.py` are modules. Up to 1.1 GB of
memory, 25 minutes for the longest.

## Math-32B: the forecast (9.2, L, Table 20)

The first program was sealed before the scores were opened. Its sealed files are in
[`experiments/forecast/method/frozen`](../../experiments/forecast/method/frozen); `math32b/` is the cleaned copy, with the
programs that fetched the run. In this order: `list_files`, `settings`, `fetch_texts`, `vocabulary`, `tokens` (puts the scores
away unseen), `fetch_b`, `fetch_head`, `prep`, `layers`, `open_marks`, then `read_rules real`, `read_words real`, `read_single
real`, `judge real`. `grams.c` has to be compiled (`cc -O3 -march=native -shared -fPIC -o grams.so grams.c -lm`). Working files:
`WORK/math32b/first/`. Two files come from the seal: copy `experiments/forecast/method/frozen/layers.json` to its folder `tmp/`, and
`experiments/forecast/method/method.sha256` into the folder itself, before you call `open_marks`.

The chain was run again from the download to `read_single` for the data set: 25 minutes, 1.5 GB of traffic. The rewards have the sealed
checksum, and all 153,600 readings are the same as before, to the last bit. The equations are in the
[data set](https://huggingface.co/datasets/Ely2ba/rl-can-be-unscrambled/tree/main/runs/math_32b).

`math32b_second/` was written apart from it: `fetch`, `words`, `white`, `gather`, `judge`, `pairs`; `push.c` as above. Working
files: `WORK/math32b/second/`. 3 GB of traffic, 2 GB of memory and about an hour each.

## Judged-49B: one change of 86 updates (9.1)

The first program is `main_pass.py` and `exam_far.py` in [`lora_runs/judged`](../lora_runs/judged). `judged49b/` is the second
one: `words49`, `lists49`, `vec49 v7`, `vec49 v8`, `grid49 v8 t43 1-43`, `exam49 v8 t43`, the same for `v7` (the twin without a
penalty); `text49` reads the texts alone. It takes logs and changes of the weights from `WORK/logs/judged/` and writes to
`WORK/judged49b/out/`. 2 GB of memory.

## Contest-27B: 48 runs, first and last checkpoint (9.1), and limits of hidden rewards (9.2)

`contest27b/` takes logs and adapters from `WORK/logs/contest/`, made by [`lora_runs/contest`](../lora_runs/contest). In this
order: `prep`, `words common`, `engine far <folder>` for every run, `collect <folder> WORK/contest27b/chains`, `limits <folder>`.
`rules` checks the four reward rules against the trainer's own curves; `ana`, `rr`, `clean`, `core`, `base` are modules. About 10
minutes and 2 GB of memory for a run.

## Collecting

| program | purpose |
|---|---|
| `make_spacing.py` | the table of published settings, collected by hand from model cards and configuration files: `WORK/spacing/curve.json` to `data/distance/spacing.json` |
| `make_data.py` | everything else to `data/distance`; its first lines name the inputs from other folders. It rounds and packs, and computes nothing that the check could compute |

What `WORK` holds from other folders: `logs/own_<run>_<step>.npz`, `hd/`, `rows/`, `judge/` from
[`full_weights`](../full_weights); `logs/judged/`, `judged/`, `logs/contest/`, `contest/`, `text/` from
[`lora_runs`](../lora_runs).

## What is not here

- **The script that put the limits of Coding-32B, Repair-30B and Judged-49B into one table** (`WORK/limits/curve.json`). The
  limits come from `coding32b/main.py`, `repair30b_second/beside_grid.py` and `lora_runs/judged/exam_far.py`, each with the z of
  the known reward beside it. These are the 46 points that fix the constant and 22 of the 60 test points; the other 38 come from
  `contest27b/limits.py`.
- **The readings behind two comparisons on Coding-32B**: 97.7% against 97.4% for the signs of 5,120 numbers, and the first reading
  of one run (90.4%, 86.6%). Only the results were kept; `data/distance/settings.json` holds them, and the check marks them with a
  star.

- **The programs that subtract a hidden reward from the checkpoints** (one paragraph of Section 10). Their results for every false
  log are in `data/distance/hidden_on_purpose.npz`; `make_data.py` takes them from `WORK/subtraction/`.

## What was tested after cleaning

| programs | test |
|---|---|
| `coding32b/`: `prep`, `rnd`, `rot`, `singles`, `counts` | run again from our copies of the public files: the accuracies at all distances are the old ones to four digits |
| `repair30b_one_bit.py`, `repair30b_counts.py`, `repair30b_two_checkpoints.py read` | run again: the old numbers |
| `contest27b/limits.py`, `repair30b_second/writers.py` | run again: the old results |
| `make_data.py`, `make_spacing.py` | run: `data/distance` comes from them |
| everything else | compiled, and checked for undefined names; the mathematics was not touched. Most of it needs the network and hours |
