# Programs: two logs that look the same

They make the files in [`../../data/false_logs`](../../data/false_logs) and the strengths of the three older runs. The test itself, its false logs and the judge of the texts are the sealed programs of the final exam in
[`../../experiments/exam`](../../experiments/exam_README.md) and [`../../experiments/exam_after`](../../experiments/exam_after); the programs here import them unchanged and point them to the tables of the older runs. The two LoRA runs have their own package:
[`../../experiments/late`](../../experiments/late).

Everything large lies in the folder that the variable `WORK` names (`./work` without it). The working files of the Repair runs come from [`../full_weights`](../full_weights): `logs/own_<run>_<step>.npz` (`compact_log.py`), `repair32/blk/`, `sched.npz` and `head_<step>.npz` (`repair32/walk.py`, `used.py`, `heads.py`), `truth32.npz` (`repair32/key.py`).

| program | purpose | input | output | needs |
|---|---|---|---|---|
| `rows_repair_30b.py <1\|2>` | how far every row of the output matrix moved, from the first to the last model and in every ten steps, along the direction that the change itself gives | `logs/`; output matrices of the public checkpoints, by byte range | `rows/` | network (16 and 11 GB pass through), torch, 1.5 GB of memory |
| `older_runs.py store` | the log of Repair-32B as one table per step | `repair32/blk`, `truth32.npz` | `repair32/steps/` | 3 minutes, 140 MB |
| `older_runs.py test <run> C\|T` | the test of the two logs: 600 false logs and three kinds of true ones; C final version, T first version | the tables above | `two_logs/<run>/twologs_C.npz` | 10 to 30 minutes, 1 GB |
| `older_runs.py judge <run>` | the judge who reads only the texts, on the same logs | the tables above; the counts of the weights in `experiments/exam/rehearsal` | `judge/judge_<run>.npz` | 2 to 3 minutes |
| `judge_lora.py run3\|tests32` | the same judge on the two LoRA runs, keeping its value for every word | `coding_32b/` or `tests_32b/`: their logs, one table per step, as the README of [`experiments/late`](../../experiments/late) describes them | `judge/judge_<run>.npz` | half a minute |
| `learned_from_false_log.py <run> [words] [shares] [part]` | the test as an auditor has to run it: everything learned from the false log; in the Repair-30B runs also the same logs made true | the tables above | `two_logs/<run>/learned.npz` | 5 minutes a word; in Repair-32B 50 seconds a log |
| `tables_from_data_set.py <folder>` | the tables of Repair-32B from our data set on Hugging Face, without the 45 GB log | `runs/repair_32b` of the data set; the output matrix of the start model, by byte range | `repair32/` | 5 minutes, 2 GB of memory |
| `weights_of_steps.py <run>` | how much of the rewards of each ten steps has arrived in the final model: as the test learns it, and as the checkpoints in between show it | the tables above | `two_logs/<run>/weights.npz` | 5 minutes |
| `one_line.py <log> <tokenizer> <output>` | which responses of the second Tests-32B run hold the line that switches the tests off | the log tables of [`experiments/late/fetch.py`](../../experiments/late/fetch.py) | `data/false_logs/one_line.npz` | 3 minutes |
| `make_data.py` | collects the files of `data/false_logs` | all of the above; `tokenizers/qwen3.json` and `olmo3.json`, the `tokenizer.json` of the start models, and `o200k_base.tiktoken`, the public vocabulary behind gpt-oss | `data/false_logs/` | 5 minutes |

`<run>`: `r30-1`, `r30-2` (Repair-30B, first and second run), `r32` (Repair-32B). All programs need Python 3.11, numpy 2.2.6, torch 2.10.0 (processor only) and tokenizers 0.22.2, on Linux with an x86-64 processor that knows AVX2: the sealed package
brings its sums as a compiled library. One processor core is enough.

**Tried on our machine** with these versions: `store` gives tables with the same numbers as the old ones; `test r30-2 C` gives the sealed file in `experiments/exam/rehearsal` again, number by number, and `judge` all three stored files; `judge_lora.py run3` gives the
stored counts; `weights_of_steps.py` gives the correlations of the paper; `learned_from_false_log.py` was repeated for two words in the Repair-30B runs and made the numbers of Repair-32B; with the tables of `tables_from_data_set.py`,
`test r32 C` gives the counts of the paper again and the sealed strengths to within 0.03, because the data set is rounded. `rows_repair_30b.py` was tried on made-up matrices against the program that it replaces, not against
the public files. `judge_lora.py tests32` could not be tried, because that log is no longer on our machine.

**Words** in the imported programs: *answer* is a response, *question* a prompt, *pay* a reward, *mark* a score, *save* a checkpoint; *struck out* means entered as a failure; `X` is the true log in which the word changes places with real failures, `H` the
one that asks only about the word's real failures.
