# Programs: rewards read from the output matrix, all weights trained

They made the data of Sections 3.1 and 5.1 to 5.5, Appendices A.1, B and C and Figures 2, 4, 5, 6, 13 and 15 (short version: Section 3, Figure 2, Appendices D, E and F) from four public runs: Repair-32B, two Repair-30B runs and a
model that learned the responses of the first of them by imitation.

**Start with [`recipe.py`](recipe.py).** It is the whole method in one file, written from Appendix B alone, and runs from this repository:

    python programs/full_weights/recipe.py                          # 94.8% of 2,836 pairs, ten seconds
    python programs/full_weights/recipe.py 20 counts no_gamma       # the same with one thing changed at a time

It takes what each response wrote and how unexpected it was, and how far each row of the output matrix moved between two checkpoints, and gives one number for every response. No reward enters.

**The programs that the paper cites by line.** Table 13 (short version: Table A.4) names lines of `reader.py`, `claim1.py`, `head.py`, `beta.py`, `peek.py` and `full.py`. They stand here with the same line numbers, so they are dense and were not
formatted; only paths and names were changed. `python check.py full_weights` looks each constant up on its line.

**Words.** The older programs say *answer* for response, *question* or *task* for prompt, *mark* or *score* for the reward in the log, *pay* for what trains (reward minus mean), *save* for checkpoint and *stretch* for the interval between two checkpoints.
A *push* is the sum of 1 - p over the places where a response wrote a token (p: its probability). *Run 1* and *run 2* are the first and second Repair-30B run, *run 3* the imitation run.

**To run them from scratch** set `WORK` to an empty folder with 5 GB of room and follow the tables from top to bottom. Every file is fetched at a fixed revision ([`full_pins.json`](full_pins.json)), piece by piece, and nothing of it is
executed. The public task set that the text judge uses is pinned in `text_judge/changes.py`. Python 3.11 or newer with numpy and scipy, for the logs pyarrow, for the text judge torch.

## The Repair-30B runs and the imitation run

| program | purpose | reads | writes to `WORK` | needs |
|---|---|---|---|---|
| `compact_log.py 1 1-200`, `2 1-133` | one small file for each step of a log: which token each response wrote, how often, how unexpectedly | public logs | `logs/` | 2 GB of memory, seconds for a step |
| `beta.py` | the direction along which a trained token moves, from the imitation run, in which there are no rewards | `logs/`, four checkpoints | `beta.npy` | 2.5 GB of traffic |
| `head.py 1`, `3` | how far every row moved between neighboring checkpoints, along three directions | `logs/`, `beta.npy`, all checkpoints of a run | `hd/` | 13 and 6 GB of traffic, 1 GB of memory, 30 minutes |
| `claim1.py 1 0,1`, `3 0,1`, `120 0,1` | **the readings of the first run and of the imitation run**, with `reader.py` | `logs/`, `hd/` | `out_b*.npz` | 1 GB, 15 to 35 seconds for an interval |
| `row_changes.py logs`, `heads`, `rows`, `own` | the same movements for the programs below, and the strongest direction of every interval | `logs/`, all checkpoints | `dl/`, `dl2/`, `rows/` | 30 GB of traffic, 2.5 GB of disk, 30 minutes |
| `peek.py 100 110` | the direction that serves both runs, from two checkpoints of the first | `dl/` | `dl/y_100_110.npz` | a minute |
| `second_run.py first`, `second` | **the two readings of the second run:** 83.9% with the program as it was frozen before, and the one of Section 5.5 | `dl2/`, `rows/`, `logs/` | `second/` | 1 GB, two minutes for an interval |
| `view_log.py`, `input_rows.py` | which tokens each response had in view, and which rows of the input embedding changed (Figure 15) | public logs, all checkpoints | `views/`, `input/` | 15 GB of traffic, 20 minutes |
| `full.py fetch`, `table` | a second program for both runs, complete in one file (with `hub.py`), written after the readings above | public files | a folder of your choice | 1 GB of disk for a run |

`row_changes.py` and `peek.py` take turns: `logs` and `heads 100 110` first, then `peek.py`, then `rows` and `own`.

`common.py` and `net2.py` are shared by the programs above. `full_direction.npy` is the direction that `peek.py` finds, as `full.py` uses it. `third_direction.npy` is the strongest direction of the second run between steps 60 and
70; `head.py` and `beta.py` only compare with it.

## Repair-32B, read blind (folder [`repair32/`](repair32))

The order of the log, who was trained on and who was rewarded, all found before a reward was opened. What was sealed and what came out: [`experiments/blind_reading`](../../experiments/blind_reading).

| program | purpose | reads | writes to `WORK/repair32` | needs |
|---|---|---|---|---|
| `tables.py`, `first_change.py` | which rows of the input embedding changed before which checkpoint | the start model and 18 checkpoints | `emb_*.npz`, `first.npy` | 30 GB of traffic, 2.5 GB of memory, ten minutes |
| `walk.py` (with `parse.py`) | one pass over the log; every response becomes a few numbers | the public archive | `blk/` | 45 GB of traffic, forty minutes |
| `order2.py`, `sched.py`, `used.py` | which block of the log belongs to which step, and which responses a step used | `blk/`, `first.npy`, `map.json` | `sched.npz` | a minute |
| `proof.py`, `resolve.py`, `pairs.py`, `clock3.py` | which prompts were trained on; two checks of the order | `blk/`, `emb_*.npz`, `sched.npz` | `final_*.npz`, `fate.npz` | six minutes |
| `axis.py`, `heads.py`, `hist.py`, `axes_all.py` | how far the rows of the output matrix moved, along 24 directions; how strongly each word was pushed | 18 checkpoints, `blk/`, `fate.npz` | `axes.npz`, `head_*.npz`, `hist.npz`, `axis_by_stretch.npy` | 45 GB of traffic, 2.5 GB, fifteen minutes |
| `stage1.py`, `stage2.py` | the best mix of these directions, learned from two halves of the words against each other | all of these | `stage2.npz` | 1 GB, ten minutes |
| `final2.py` (with `model.py`, `decode2.py`), `seal.py` | **the reading**, and its checksum | all of these | `pay_*.npz`, `reading.npz` | 3.5 GB, an hour |
| `truth.py`, `key.py` | the trainer's rewards. They were not used for the reading | the public archive | `batches/`, `WORK/truth32.npz` | 45 GB of traffic, forty minutes |
| `score.py` | the reading against the rewards, point by point | only files of this repository | nothing | seconds |
| `words_of_one_response.py` | words that only one trained response wrote (Figure 6) | `blk/`, `head_*.npz`, `stage2.npz`, `truth32.npz` | `words_of_one_response.npz` | two minutes |

`map.json` is an input, too; a copy lies in `experiments/blind_reading`. It was written by hand from the number of files in each block, and `order2.py` shows from the checkpoints that it is right.

## Our best guess from the text (folder [`text_judge/`](text_judge))

The rival of the weights: which of two responses was rewarded, by someone who reads only? It compares the edits of a response with the true fix of the task and with other attempts at the same task whose rewards are known.

| program | purpose | reads | writes to `WORK/judge` | needs |
|---|---|---|---|---|
| `texts32.py`, `texts30.py` | the edits and test runs of every response | public logs | `txt/`, `txt30/` (texts of others: they stay on your disk) | 40 minutes |
| `changes.py 32`, `30` | the change that every response made to the source files, against the true fix | `txt/`, `txt30/`, the public task set | `patch_*.npz`, `patch30_*.npz` | 2 GB, 15 minutes |
| `columns.py` | everything that can be known without a reward, and how alike the attempts at a task are | these, `logs/`, `repair32/blk/` | `columns32.npz`, `columns.npz` | 1.5 GB, two minutes |
| `judge.py 0 other`, `0`, `1 other`, `2 other` | **the guesses of Table 14:** they also know the rewards of the other half of the run | `columns*.npz`, `patch*.npz` | `gen_*.npz` | torch, 4 GB, four minutes each |
| `judge_other_runs.py`, `judge_by_hand.py` | the guesses that know no reward of the run (81.4%), and no reward at all (70.1%) | `columns*.npz` | `r2.npz`, `reader32_half.npz` | two minutes |

## Into `data/`

`python make_data.py` turns the working files into [`data/full_weights`](../../data/full_weights) (1 GB, ten minutes).

## What was tested

These files are cleaned copies of the programs that we used. What needs no network was run again on our old working files and compared with the old results:

- The same numbers, up to the seventh digit or better, came from `claim1.py` with `reader.py`, `recipe.py`, `second_run.py` (two of the twelve intervals) and `make_data.py`; from all steps of `repair32/` that start from the small log and the movements of the rows, up to `seal.py`, which made
  `reading.npz` with the sealed checksum again; and from `columns.py`, `judge_other_runs.py` and `judge_by_hand.py`.
- `final2.py` and `judge.py` need more memory than we had for the test. They were compared with the old programs on a part of the words and on a fifth of the prompts: no difference.
- The programs that read the public files were tried on small made-up files in the same format, not on the public ones: `compact_log.py`, `view_log.py`, `row_changes.py`, `input_rows.py`, `tables.py`, `axis.py`, `heads.py`, `walk.py`, `truth.py`, `key.py`,
  `texts32.py`, `texts30.py`, `changes.py`. `beta.py`, `head.py` and `peek.py` were started with made-up matrices to see that they still run. `full.py` and `hub.py` were not run again.
