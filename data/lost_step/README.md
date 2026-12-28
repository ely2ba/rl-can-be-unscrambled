# Data: a lost training step, and hidden ones that can be checked

For Sections 3.3, 4.1 and 4.2, Table 4 and Table 16, Figures 1 and 8 to 12 and Appendices A.3, E and F of the paper (short version: Sections 1
and 2, Figure 1, Appendices B, C and T). `python check.py lost_step` recomputes the paper's numbers from these files. The programs that made them are in
[`programs/lost_step`](../../programs/lost_step).

**Hide a step yourself.** The four run files hold all that is needed: which rows of the input embedding changed before which checkpoint, and which words
each step had in view.

    python programs/lost_step/hide_a_step.py first 137

```
first, step 137 hidden: 13 rows moved without a cause; named: step 137 (lead 15.2)
their words, among others: ' DH', ' ICE', '-Con', ' Responsible', 'byter', '.vol', '收到'
with the later files renumbered, so that nothing seems to be missing: [137, 137]
```

**The runs.** In all of them a model learns to repair software with an editor and a shell. Every step has 64 prompts with eight responses each.

| name here | in the paper | on Hugging Face | revision | checkpoints |
|---|---|---|---|---|
| `first`, 1 | Repair-30B, first run | `ftajwar/step_<n>_uniagent`; log `datasets/ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts`: 199 steps, the file of step 50 is missing | log `85924b2b30fd6b62c9d33adf02fcc9cff1682087` | every 10 steps to 200 |
| `second`, 2 | Repair-30B, second run | `ftajwar/step_<n>_uniagent_ours`; log `datasets/ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts-r2e_moe_maxrl_09111923` | log `bd9d36cd2e029db3afc2634c2b0efc18033b512c` | every 10 steps to 130 |
| `repair32b` | Repair-32B | `PGCodeLLM/AgenticRL-blackbox-260401_231502_cd7fb81c` | `baed682659a37b094d7d0b37e58da652c4664a46` | after steps 9, 19 ... 179 |
| `imitation` | imitation of the first run | `max-rl/sft_last200_qwen3_30b_a3b_r2e_checkpoints` | `d8d4cbf496719813789849a7b4184d3eb6bdd616` | every 20 updates to 180, and 199 |

The revisions of the 33 checkpoints of the two Repair-30B runs are in [`full_pins.json`](../../programs/full_weights/full_pins.json). Start model:
Qwen/Qwen3-30B-A3B-Instruct-2507, for Repair-32B Qwen/Qwen3-32B. The tasks come from `datasets/R2E-Gym/R2E-Gym-Subset`
(`2e8108ff942f24fcb5686badfaf7f9a8808566d5`).

**No text is here.** The files hold numbers, sets of words for each step, paths of files and short commands. No order of words within a response is
given. `step` and `response` (0 to 511, the row of the public file) lead back to the original.

**More:** which rare words each of 145,374 prompts, files and outputs held is in [`tests/lost_step`](https://huggingface.co/datasets/Ely2ba/rl-can-be-unscrambled/tree/main/tests/lost_step)
of our data set, with an example that names the files of a step you hide yourself.

**Words used here.** A *word* is a token of the model's list, given by its number; `words.npz` has the text. A *row* is the row of this word in the input
embedding. A response was *trained on* if it entered the update: in the first run all responses with loss to prompts with one to seven
successes of eight, in the second the successes of prompts with fewer than six. A word is *in view* of a response if it stands before its last token
with loss, in the prompt, in a tool output or in its own text. An *interval* reaches from one checkpoint to the next.

| file | bytes | one row is |
|---|---|---|
| `first_run.npz`, `second_run.npz` | 3.7, 2.7 MB | one word (rows moved, steps that had it in view); one response (prompt, success, trained on or not) |
| `repair32b_run.npz`, `imitation_run.npz` | 3.1, 1.8 MB | one word, as above |
| `words.npz` | 0.8 MB | one word: its text |
| `moved_numbers.npz` | 5.3 MB | one row that a single response pushed: its stored numbers at five checkpoints (Figures 8, 9 and 11) |
| `dates.npz` | 59 kB | one row: how likely is a push at each update? |
| `texts_step50.json` | 3 kB | one text that the lost step had in view |
| `other_files.npz` | 12 kB | one file of a Python package, for comparison |
| `written_words.npz` | 62 kB | one word: did its row in the output matrix move, too? |
| `uploads.json` | 13 kB | one upload to the public logs, with its time |
| `opened_files.npz` | 1.4 MB | one response and a file that it opened |
| `commands.npz` | 40 kB | one command: how many trained responses of each step ran it |
| `names_80_steps.json`, `words_80_steps.npz` | 112, 147 kB | one of 80 hidden steps: files and words that programs with and without the weights named (Table 4) |
| `blind_16_steps.json` | 90 kB | one of the 16 steps that were read blind: every name with its confidence |
| `small_gaps.npz` | 1.5 MB | one response; one row that moved, with the responses that hold its word (Table 16) |
| `false_masks.json`, `coding_products.npz` | 10 kB, 5.0 MB | false claims about masks (Appendix F) |

Arrays of bits are packed with `numpy.packbits`; `numpy.unpackbits(x, axis=1)` opens them.

## first_run.npz, second_run.npz

`python programs/lost_step/hide_a_step.py` shows how they are used (class `Run`).

| array | type | meaning |
|---|---|---|
| `checkpoint` | int16 | step of every checkpoint: 10, 20 ... |
| `changed` | uint16, 151,936 x checkpoints | how many of the 2,048 numbers of the row differ, bit by bit, from the checkpoint before |
| `view` | bits, 151,936 x steps from 0 | was the word in view of a response that was trained on in this step? `unpackbits(view, axis=1)[:, :last + 1].T` is [step, word] |
| `text` | bits, 151,936 x steps from 0 | did the word stand in any text of the step, trained on or not? First run up to step 100, second up to 130 |
| `kept` | bits, 151,936 | first run only. After step 100 only these words were looked up: those that in some window of twenty steps at most one step had in view. All others count as seen |
| `prompt` | uint8, steps x 512 | number of the prompt within the step; 255: no such response, or the lost step |
| `question` | int16, steps x 512 | number of the task, the same in both runs; -1: none |
| `success`, `trained`, `empty` | bits, steps x 512 | solved; trained on; no token with loss |
| `single_at`, `single_word`, `single_response` | uint32, uint32, uint16 | words that exactly one trained response of the step had in view: `single_word[single_at[s] : single_at[s + 1]]` for step s, and this response. In both runs only words that are in `kept` of the first |
| `alone_word`, `alone_step`, `alone_response` | uint32, int16, int16 | words that from step 1 to the next checkpoint exactly one response with loss had in view, trained on or not (Sections 3.3, A.3). First run up to step 100 |

267 of the 151,936 rows are spare and belong to no word. They never move and count among the 88,150 rows whose word occurs nowhere.

## repair32b_run.npz, imitation_run.npz

`checkpoint`, `changed` (in Repair-32B of 5,120 numbers) and `view` as above, `text` for Repair-32B. The steps of Repair-32B come from the trainer's batch
files. The imitation run learned one step of the first run's log per update, all responses, whatever their reward; its `view` counts updates 0 to 199,
`log_step` (int16) is the step that each update learned, and `kept` holds for updates that learned steps after 100.

## words.npz

`text` (uint8): all words behind each other, UTF-8 bytes. Word i is `text[at[i] : at[i + 1]]`; `at` is uint32. The list is that of the Qwen3 tokenizer (Apache License 2.0).

## moved_numbers.npz

Numbers near zero are stored finely enough to show a single push. 4,171 rows: 2,256 of the first run and 1,734 of the second that a single response of
steps 41 to 60 pushed, and the 181 rows of the lost step.

| array | type | meaning |
|---|---|---|
| `run`, `step`, `response`, `word` | int8, int8, int16, uint32 | which row; step 0, response -1: the lost step |
| `place` | bits, 4,171 x 2,048 | which numbers of the row are listed: those between -1/256 and 1/256 at the start |
| `start` | uint16 | these numbers in the start model, row after row, as the 16 bits of a bfloat16 |
| `at_50` | uint16 | exclusive or of `start` and the bits at the checkpoint of step 50 |
| `at_60`, `at_70`, `at_80` | uint16 | exclusive or with the checkpoint before |
| `other_step`, `other_word`, `other_checkpoint` | int8, uint32, int8 | up to 70 such rows of every other step of the first run from 1 to 40 and 61 to 100, drawn by lot, and the second checkpoint after the step |
| `other_place`, `other_start`, `other_later` | as above | numbers between -1/512 and 1/512, at the start and (exclusive or) at that checkpoint |

`programs/lost_step/date_rows.py` opens the file (class `Rows`).

## dates.npz

Logarithms of the likelihood that the row was pushed at a given update, from these numbers.

| array | type | meaning |
|---|---|---|
| `step`, `response`, `word` | int8, int16, uint32 | 343 rows of the first run: 166 of the lost step (0) that no later step up to 60 had in view again, and 177 of steps 47 to 49 |
| `later` | int8 | the second checkpoint that was used, 60 or 70 |
| `changed_first` | int16 | numbers of the row that had changed at the checkpoint of step 50 |
| `updates` | int8, 16 | updates counted back from the checkpoint: 1 to 4 lie in step 50, 5 to 8 in step 49, 0 to -3 in step 51 |
| `restart`, `no_restart` | float32, 343 x 16 | if the optimizer begins a new count after step 50, and if it counts on |
| `known_run`, `known_checkpoint`, `known_step`, `known_response`, `known_word` | small integers | 356 rows of the last steps before checkpoints of both runs, for comparison |
| `known_from`, `known` | int8, float32, 356 x 12 | first of the twelve updates that were tried, and the likelihoods |

`python check.py lost_step --raw` makes them again from `moved_numbers.npz`.

## What step 50 had read and written

- `texts_step50.json`: seven texts. `text` says what it is, `step` and `response` name a response of another step that opened it, too. `words`: its words that no trained
  response of steps 1 to 60 had in view. `other_words`: the same for all other texts that this response opened. `group`: the rows of the lost step that move
  together and led to the text (Figure 9).
- `other_files.npz`: 10,072 files of Python packages on our own machine with at least five such words. `words` and `moved` (int32): such words, and how many of their
  rows moved around step 50. `license_list` (bool): three copies of the list of software licenses, which are left out of the comparison.
- `written_words.npz`: `known_*`, 1,177 words that only the last step before a checkpoint can explain: checkpoint, word, whether a trained response wrote it or only read it,
  and how far the row in the output matrix moved, in units of the line that 99% of the silent rows stay under. `lost_*`: the same for the 166 words of the lost step;
  `lost_logged`: a logged response of steps 41 to 60 wrote the word; `lost_direction`: movement along the common direction, negative: down. `single_*`: 6,752 words
  that one response wrote in known steps, whether it scored above the average of its prompt, and the movement of the row.
- `uploads.json`: run, time (UTC) and step of every upload to the two public logs, from their public list of changes.

## opened_files.npz, commands.npz

Which response opened which file, for all 329 logged steps of the two Repair-30B runs.

| array | type | meaning |
|---|---|---|
| `step_run`, `step_number` | int8, int16 | run and number of the 329 steps |
| `step`, `response`, `path` | uint16 | 832,966 rows: place of the step in these lists, response, path |
| `in_view` | bool | the response was trained on, and the output began before its last token with loss |
| `shown` | bool | shown by the editor or by a plain command such as `cat`; false: only edited |
| `long` | bool | at least 30 tokens of it were shown |
| `path_text` | uint8 | 40,849 paths, UTF-8, separated by line ends, without the folder `/testbed/`. `~/` stands for the home folder of the sandbox. `?`: a piece of a command, not a path |
| `own_script` | bool | per path: a script that the model wrote itself |

`commands.npz`: `text`, 588 commands that trained responses ran in at least twenty steps of a run, separated by line ends; `viewers` (uint16, 588 x 329), how many
trained responses of each step ran them.

## names_80_steps.json, words_80_steps.npz

Forty steps of each run were hidden and their texts named. One entry per step in both files, in the same order.

| field | meaning |
|---|---|
| `run`, `step` | the hidden step |
| `files` | files that the program named from the weights |
| `forecast`, `questions` | as many names from two programs that see only the logs of both runs: a forecast, and one that works out the questions |
| `questions_rare` | names of the second program among files that fewer than 5% of the other steps opened |
| `commands_named`, `commands_right`, `texts_named` | commands named from the weights, how many of these had been run, all named texts |
| `random_words` | names that came out when random words took the place of those that had moved: [the words fit, the text had been opened by accident] |
| `tokens_read`, `tokens_named_rightly` | tokens that the trained responses of the step had in view, and the part of them that stands in rightly named texts |

`words_80_steps.npz`: `named[named_at[k] : named_at[k + 1]]`, the words that the program named in step k; `rival`, `rival_at`: rare words named without the weights. `own_*`: 1,715
words that the weights took for the model's own (first run): step, word, direction said (true: up), really written, really above the average of its prompt.

## blind_16_steps.json

The test in [`experiments/lost_step_blind`](../../experiments/lost_step_blind). One entry per step; `case` is its number there.

| field | meaning |
|---|---|
| `files` | every named file: `file` its path, `library` its number in the sealed answers, `confidence` as sealed, `verdict` of the sealed scoring program (right, partly: its text was on the screen in another way, wrong) |
| `commands` | the same for named commands, without their text |
| `word_groups` | `words`, whether one trained response wrote them (`right`), the direction stated by the analyst (1 up, -1 down, null: none) and whether it was right |
| `program_alone` | files that the analyst's program had named with 80% or more before the analyst corrected its list by hand |
| `rival`, `rival_rare` | as many files, named without the weights by `rival_questions.py`: for all names with 80% or more, and for those that fewer than 5% of the other steps opened |
| `two_programs` | files that the programs of both analysts named with 80% or more (`both`), or only one of them (`one`), and as many names without the weights. Not for step 5 of the second run |

## small_gaps.npz

For each run (`first` up to step 100, `second`, `repair32b`):

| array | type | meaning |
|---|---|---|
| `<run>_step`, `_prompt`, `_repository`, `_trained` | uint8, uint16, int8, bool | one entry per response |
| `<run>_text_many`, `_text_interval` | uint16, uint8 | one entry per row that moved and whose word stands only in trained responses or in one prompt: how many responses hold the word up to the end of the interval in which the row moved first, and this interval |
| `<run>_text_who` | uint32 | these responses, row after row |
| `<run>_view_many`, `_view_interval`, `_view_who` | the same | counting only trained responses that had the word in view |

## false_masks.json, coding_products.npz

`false_masks.json` holds results of simulations, not single responses. `environments`: 50 groups of tasks in four runs, number of responses and the weight that is read for
their reasoning (true value 1). `curves`: for each run and claim the share of false claims that were noticed, by the number of responses concerned.
`sizes`: Sales-27B, the weight that comes out if the doubtful words are left out of the optimizer's step sizes, or counted.

`coding_products.npz` holds one run in full, Coding-32B, for `programs/lost_step/false_masks.py`: 151 steps of `apollo-research/rl-dynamics-parent-run-3` (run 0) and `-run-4` (run 1). Revisions:
[`data/lora_runs`](../lora_runs).

| array | type | meaning |
|---|---|---|
| `run`, `step`, `live` | int8, int16, bool | step; whether it can be read |
| `gram` | float32, 151 x 128 x 128 | inner products of the pushes of 64 responses with each other: reasoning of each response first, then the rest of each response |
| `read` | float64, 151 x 128 | inner product of each push with the change of the weights along the reading direction |
| `size` | float64 | size of the change of the step |
| `advantage`, `prompt`, `trained`, `level` | float64, int8, bool, int8; 151 x 64 | reward minus mean of the prompt; prompt within the step; trained on; level of the contest, 0 to 6 for A to G, -1: none |
