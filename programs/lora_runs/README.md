# Programs: rewards read from LoRA adapters, and which tokens carried loss

From public checkpoints and logs to [`data/lora_runs`](../../data/lora_runs), for Sections 3.2, 5.3 and 5.6 and Appendices C, D and O of the paper (short
version: Table 1, Appendices F and T). You do not need any of this to check the paper; `python check.py lora_runs masks` starts from the data.

**Start with [`read.py`](read.py).** Its 139 lines hold the whole idea: take the momentum out of the change of an adapter, write down in which
direction every response pushed, and solve for how hard. [`apollo.py`](apollo.py) applies it to the Coding-32B runs, [`sales.py`](sales.py) to Sales-27B;
[`test_read.py`](test_read.py) trains a small made-up model and reads the rewards back.

    pip install numpy pytest && python -m pytest programs/lora_runs/test_read.py
    cd programs/lora_runs
    python apollo.py fetch $WORK/coding_fetched run-3:61:157 run-4:61:117      # 3.2 GB of traffic
    python apollo.py table $WORK/coding_fetched run-3:61:157 run-4:61:116
    python sales.py fetch $WORK/sales && python sales.py table $WORK/sales      # 0.8 GB

**Lines that the paper cites.** Appendix B names lines of `apollo.py` and `read.py`. Both stand here with the same line numbers, so they are dense and
were not formatted; in `read.py` a name was taken out of the first docstring. The constants on these lines belong to this first program. The first reading of
all five Coding-32B runs (94.3%, `coding/reads.py`) follows the same idea. The 95.6% of Table 14 come from the final programs in `coding/`: every written token is compared with
the tokens that could have stood in its place, not with the mean row; the pushes are divided by their usual size in each output; ridge 0.3; and the readings
are multiplied by the length of the response to the power 0.2.

**Words.** Most of these programs are older than the paper and use shorter words: *answer* for response, *question*, *problem* or *lot* for prompt, *pay* for reward or
advantage, *mark* or *claim* for the logged score, *fine* for penalty, *save* for checkpoint, *word* for token, *push*, *fingerprint* or *side* for the
direction in which a response moves the output, *stretch* for the interval between two checkpoints, *Apollo* for Coding-32B, *lab4* for Contest-27B. In the
Judged-49B programs `v7` is the twin run, `v8` the penalized run, and a *round* a training step.

## Set-up

Python 3.11 with numpy and scipy; torch (on the processor) for `tests/`, `contest/`, `judged/`; tokenizers and pyarrow for the logs of Tests-32B and
Contest-27B, `finished/` and some of `masks/`; jinja2 for `finished/`; requests for `masks/gradient.py` and `tables_of_steps.py`; gcc for
`contest/fast.c`. Everything below was run on one core. All files go into one folder:

    export WORK=/some/folder OMP_NUM_THREADS=1
    mkdir -p $WORK/{text,layers,masks/results,sales,coding_fetched} $WORK/logs/{coding,tests,contest,math} \
             $WORK/coding/{in,b,sum,sum2,out} $WORK/tests/{b,out} $WORK/judged/out/{far,exam}

Run every program from its own folder. The tables follow the order in which the programs need each other; the exact calls stand in the
first lines of each program. Modules are not listed.
"Traffic" is what is downloaded for the runs of the paper; matrices are fetched by range requests, nothing whole is stored. Where no time is given, we did not note it.

## Table 14, first column: the readings

### `coding/`: Coding-32B, five runs

| program | purpose | writes to `WORK` | needs |
|---|---|---|---|
| `fetch_log.py`, `fetch_steps.py` | logs of all steps; learning rate and number of tokens of each step | `logs/coding/`, `coding/steps.json` | 3 GB of traffic |
| `word_tables.py count`, `fetch_start.py norms`, `head`, `word_tables.py table ...` | tokens that count, rows of the output matrix and norms of the start model, one row per response and token | `coding/in/` | 0.3 GB |
| `fetch_b.py` | matrices B of layers 48 to 57 at every checkpoint | `coding/b/` | 2.5 GB, 8 minutes |
| `prep.py`, `prep_abs.py`, `reads.py` | first reading of all five runs, with several directions | `coding/sum/`, `coding/out/reads.npz` | 10 minutes |
| `ngram.py`, `ngram2.py` | which tokens could have stood at a place | `coding/ng*.npz` | minutes |
| `prep2.py`, then `GAM=.2 python reads2.py g .3 reads3` | **the final reading** | `coding/sum2/`, `coding/out/reads3.npz` | 1 to 4 minutes a run |
| `tables.py` | one line per step and one per response | `coding/out/answers.csv.gz` | seconds |
| `blind_fetch.py`, `blind_read.py` | the first reading of run-1 and run-2, without any reward (93.7%) | `coding/blind_logs/`, `coding/blind.npz` | 1.3 GB, 2 minutes |

### `sales.py`: Sales-27B

`fetch` and `table` as above; writes `sales/sales.npz`, 5 minutes. The first reading of this set (93.4%) came from an earlier version.

### `judged/`: Judged-49B, two runs

The logs, guessed probabilities, rows and changes of the weights come from [`programs/hidden_size/penalty_49b`](../hidden_size/penalty_49b) (6 GB of traffic). It writes to
`WORK/judged_49b`; lay it where these programs look for it:

    ln -s ../judged_49b/prep $WORK/logs/judged && ln -s ../changes ../changes/which.json $WORK/judged_49b/prep/

| program | purpose | writes to `WORK/judged/out` | needs |
|---|---|---|---|
| `vectors.py v7`, `v8`; `spectrum.py`; `partner.py`, `raw.py`, `words.py` | in which direction every response pushed; what many push alike; a never drawn response as a control | `V_*`, `metric_*`, `ansdir_*`, `partner_*`, `raw_*`, `words_*` | 2 minutes a run, 1.6 GB of memory |
| `main_pass.py v7 1` | small matrices for checkpoints one step apart | `far/` | 6 minutes, 1 GB |
| `exam_far.py v7 _k1_o0` | how fast the direction changes in the course of the run | `exam/` | a minute |
| `single.py v7` | **the readings** | `../judged_v7.npz` | seconds |
| `layers_other_step.py v7`, `layers_second.py` | one layer at a time: the control with another step's change; the second program | `WORK/layers/` | 1 and 2 minutes, up to 1 GB |

### `tests/`: Tests-32B, two runs

| program | purpose | writes to `WORK` | needs |
|---|---|---|---|
| `batches.py 0.0`, `0.02` | logs, cut into tokens and sorted into training steps | `logs/tests/`, `logs/coding/inst*`, `tests/` | 0.4 GB of traffic, 2 minutes |
| `fetch_b.py 0.0 10:401:10`, `0.02 10:391:10` | matrices B of layers 48 to 63 at every tenth checkpoint | `tests/b/` | 0.8 GB, 7 minutes |
| `vectors.py inst0.0 0 401`, `inst0.02 0 389` | pushes without probabilities, which these logs lack | `tests/out/Vcal_*`, `push_*` | `coding/in/` and the logs of 153 steps of Coding-32B; 3 minutes each, 1 GB of memory |
| `INST=0.0 python read_run.py cal .1 320`, `INST=0.02 ... 380` | **the reading**; prints the share of right pairs | `tests/out/E_*` | 1 to 2 minutes each |

### `contest/`: Contest-27B, 13 runs

| program | purpose | writes to `WORK` | needs |
|---|---|---|---|
| `start.py` (`start.py all`: 48 runs, for Section 9) | lists of files, the trainer's curves, tokenizer, tables | `contest/`, `logs/contest/` | 50 MB of traffic |
| `gcc -O3 -march=native -shared -fPIC -o fast.so fast.c -lm`, `standin.py 61 97` | how far counts in the texts can stand in for probabilities, tried on Coding-32B | `contest/dl/apollo/tab.npz` | after `apollo.py fetch`; 7 minutes |
| `make.py`, `makeb.py` | **the long fetch:** pushes of 139,520 responses; matrices B of all checkpoints | `logs/contest/` | 9 GB of traffic, 10 seconds a step (547 steps) |
| `filt.py v`, `eigall.py`, `main1.py` | whitening by the texts; **the reading** | `contest/out/E_*.npz` | half an hour, 1.7 GB of memory |

`settings.json`, `words.json`, `patterns.json`, `tasks.json`, `dim.npy`: layers, harmless words, strings, names of tasks, usual size of a push.

### Math-32B

Read by [`programs/distance/math32b`](../distance/math32b) (`read_single.py`). `math_columns.py` here takes from its files the columns for the guess.

## Table 14, last column: the text alone

| program | purpose | writes to `WORK/text` | needs |
|---|---|---|---|
| `python text_guess.py coding`, `judged`, `tests`, `contest`, `math` | guess from the words of a response, its length and, for code, its last part | `<set>.npz` | 1 to 10 minutes, up to 2 GB |
| `python sales_texts.py $WORK/sales` | the same for Sales-27B, with all texts of the episode; nine settings, the best one is printed in the paper | `sales.npz` | 5 minutes |

`text_guess.py` was written for this repository, with less memory than the original. It gives the shares and intervals of
Table 14 again; for one of them, 87.6% on pairs of a pass and a failure, see the check.

## Section 5.6 and Appendix D: which tokens carried loss (`words.py`, `masks/`)

| program | purpose | writes to `WORK/masks` | needs |
|---|---|---|---|
| `python ../words.py $WORK/sales $WORK/coding_fetched` | weight of each kind of text in Sales-27B and Coding-32B (1.00 to 1.03) | `words_steps.npz` | 5 minutes, 1.2 GB |
| `customer.py` | the customer's words: 0.17, and 1.13 if they had been trained on | `whole_steps.npz` | a minute, 1.1 GB |
| `coding_equations.py`; `sales_ids.py`, `sales_equations.py` | products of the single responses' pushes | `coding.npz`, `sales.npz` | 5 minutes, 1.1 GB |
| `false_masks.py coding`, `sales` | from how many responses on is a false claim noticed? | `draws_*.npz`, `B_*.json` | 2 and 10 minutes |
| `direct.py` | the whole program run with a false log | `results/direct_sales.json` | 8 minutes |
| `repair_repositories.py`, `repair30_parts.py`, `repair32_parts.py`; `repair_equations.py`, `repair_false_masks.py`, `repair_tool_output.py` | the same questions for Repair-30B and Repair-32B; tool output -0.09 and -0.12 | `results/` | see below; hours |
| `gradient.py` | the gradient of six real steps, reasoning and answers apart. **The only program here that runs a model** | `atoms_*.npz` | a graphics card with 16 GB, 2 hours |
| `tables_of_steps.py`, `six_steps.py` | what a step with masked reasoning would look like: 1.29 against -0.07 | `six_steps_tables.npz` | 1 GB, minutes |

The programs for the Repair runs need [`programs/full_weights`](../full_weights) and its folder `repair32` on `PYTHONPATH`, and their working files: for Repair-30B
`python full.py fetch $WORK/repair30 mean 10 100`, for Repair-32B everything in `WORK/repair32`.

## Appendix O: finished models (`finished/`)

| program | purpose | writes to `WORK/finished` | needs |
|---|---|---|---|
| `recipes.py` ... `recipes7.py` (with `library.py`, `forms.py`, `templates.py`, `models.py`) | one recipe for each of 27 models: how its public texts became the trained text, and which part every token belongs to | `work/c/` | 892 million tokens are used; the files hold more |
| `fingerprints.py` | which rows of the input embedding changed, to check the choice of the texts | `work/h/` | 56 GB of traffic |
| `places.py`, `assemble.py`, `how_far.py` | revisions and byte positions; counts under neutral codes | `set/` | minutes |
| `read_rows.py` | eight numbers for every row of the output matrix, with the sealed program `pipe3.py` | `rows/` | 98 GB of traffic, 1 to 8 minutes a model, 2 GB of memory |
| `pair1_texts.py`, `pair1_rows.py`, `pair2_texts.py`, `pair2_rows.py` | the same for the pairs of 1B models | `pair*.npz`, `pairs/` | 7 GB, 15 minutes |

The rule, its seal and the verdicts: [`experiments/finished_models`](../../experiments/finished_models). `pins.json` holds the exact revision of every repository; of the 1B models only the
branches are known.

## From the working files to the data

    python make_data.py          # coding sales judged layers tests contest math totals
    python make_masks.py         # shares six_steps false_masks finished pairs totals

## What was tested

Run again with the working files that still existed. No difference from the old files:

- `sales.py`, `sales_texts.py`, `words.py`; `coding/reads.py`, `reads2.py`, `tables.py`
- `judged/`: everything from `vectors.py` to `single.py` and `layers_other_step.py`, for the twin run; `layers_second.py`, and `single.py` for both runs
- `masks/customer.py`, `coding_equations.py`, `sales_equations.py`, `direct.py`, `six_steps.py`, and `false_masks.py` up to 0.0001
- `make_data.py`, `make_masks.py`

Run again from the download on, because the single readings of Tests-32B had been lost: `coding/fetch_log.py` and all of `tests/`. Pairs and percentages are
the ones in the paper, 76.4% of 12,132 and 69.8% of 45,293. The readings are now in `data/lora_runs/tests.npz`, and the
[data set](https://huggingface.co/datasets/Ely2ba/rl-can-be-unscrambled/tree/main/runs/tests_32b) has everything that `read_run.py` starts from.

`text_guess.py` gives the shares and intervals of Table 14. `test_read.py` passes.

Not run again, because their inputs were deleted: the other downloads, `coding/prep*.py` and `blind_read.py`, the reading of Contest-27B,
`masks/gradient.py`, `tables_of_steps.py` and `repair_*.py`, `finished/`. Only names, paths, revisions, the way a file is fetched and line breaks
were changed in them, and they compile. `contest/start.py`, `math_columns.py`, `masks/repair30_parts.py`, `finished/fingerprints.py` and
`finished/read_rows.py` were put together for this repository out of older pieces and have not met the public files yet.

Revisions of all runs: [`runs/runs.json`](../../runs/runs.json). The programs for Contest-27B take them from there, in the others they are written down.
