# Programs: a lost training step, and how to find one

They made the data of Sections 3.3, 4.1 and 4.2 and of Appendices A.3, E and F (short version: Sections 1 and 2, Appendices B, C and T). Two public
Repair-30B runs, an imitation of the first one, and Repair-32B; in all of them all weights were trained.

**The idea.** The row of a word in the input embedding moves only if the model is trained on a text that contains this word. So if a row moved and no text
of the log holds its word, a text is missing. How far the row had come at the next checkpoint tells the step, because the optimizer spreads
every push over the updates that follow. And words that moved together belong to texts that can be recognized.

## Try it: these start from this repository

numpy is enough; `date_rows.py` also needs scipy.

| program | what it does | time |
|---|---|---|
| **`hide_a_step.py first 137`** | hides a step of a log and asks the weights which one is missing. Runs: `first`, `second`, `repair32b`, `imitation`; without a number all steps, one after the other | 1 second to start, 30 ms per step |
| `date_rows.py` | dates the single rows of the lost step 50 to the update; `date_rows.py 49` those of a known step | 0.1 to 0.3 seconds per row |
| `opened_files.py first 137` | the rare files that this step had opened; `opened_files.py PIL/GifImagePlugin.py`: the steps that had opened this file | 1 second |
| `rival_questions.py` | the strongest program without the weights: it works out the questions of a hidden step from the other run and names files; with `blind` for the 16 steps of the blind test | 10 seconds |
| `small_gaps.py` | takes responses out of complete logs and counts how often the weights notice (Table 16) | 5 seconds |
| `false_masks.py` | how many false claims about masks does it take until they are noticed? Coding-32B | 2 minutes; `false_masks.py readings` 1 second |
| `open_bet.py step_00050.parquet` | compares our sealed list for step 50 with the lost file, for whoever has it ([`experiments/lost_step`](../../experiments/lost_step)). Needs pyarrow | 1 minute |

`python check.py lost_step` uses the same functions.

## From the public files to working files

Set `WORK` to an empty folder with 3 GB of room. The logs and the checkpoints are read by byte range at fixed revisions
([`full_pins.json`](../full_weights/full_pins.json), [`public.py`](from_public_files/public.py)); nothing of them is executed. Python 3.11 or newer with numpy and scipy, for the logs pyarrow, for the calls
tokenizers. Traffic: 0.6 GB for the input embedding of each of 44 checkpoints, and about 60 MB for each of 329 steps of the logs, for every program that reads them.

First, from [`programs/full_weights`](../full_weights):

| program there | writes to `WORK` |
|---|---|
| `compact_log.py`, `view_log.py` | `logs/`, `views/` |
| `full.py fetch $WORK/full mean 10 200` | `full/` |
| `repair32/`: `tables.py`, `walk.py`, `order2.py`, `sched.py`, `truth.py`, `key.py` | `repair32/`, `truth32.npz` |

and `tokenizer.json` of the start model Qwen/Qwen3-30B-A3B-Instruct-2507 as `WORK/tokenizer.json`. Then, in this order:

| program in `from_public_files/` | purpose | reads | writes | needs |
|---|---|---|---|---|
| `moved_rows.py count <run>` | how many numbers of every row changed between two checkpoints | checkpoints | `input_rows/` | 1 GB of memory, a minute per checkpoint |
| `held_words.py tasks`, `<run> <steps>` | which words stood in the texts of a step, and which were in view of trained responses | logs, public task set | `repositories.json`, `held/` | 2 GB, half a minute per step |
| `library.py keep`, `<run> <steps>` | the same for every single text, and which tool call showed it | logs | `library/` | 2 GB, a minute per step |
| `moved_rows.py keep <run>`, `other_steps` | the stored numbers of rows that a single response pushed | checkpoints, `held/` | `single_rows/` | 1 GB, a minute per checkpoint |
| `repair32b_view.py`, `imitation_view.py` | words in view, for the two other runs | `repair32/`, `views/`, `library/` | `repair32/view.npz`, `imitation_view.npz` | 1 GB, 2 minutes |
| `dates_of_rows.py lost`, `known` | how likely is a push at each update? | `single_rows/`, `held/` | `dates/` | 8 minutes |
| `single_words.py` | words that one response wrote, and the movement of their rows in the output matrix | `full/` | `single_words.npy` | 5 minutes |
| `holders.py <run>` | which responses hold the word of a row that moved | `held/`, `input_rows/`, `repair32/` | `gaps/` | 1 minute |

## The names of texts: `names/`

| program | purpose | writes to `WORK/names` | needs |
|---|---|---|---|
| `text_library.py steps`, `tables` | every prompt and tool output of the logs as a list of rare words with a name | `steps/`, `library.npz`, `view_*.npz`, `wrote_1.npz` | 3 GB of memory, half an hour |
| **`find_and_name.py 1:72 2:31`** | finds the gap, dates it and names what stood in it, without ever seeing the hidden step. `1:50` is the lost one | `answers/` | 2 GB, seconds per step |
| `judge.py <lot>` | opens the log of the hidden step and judges every name | `judged_*.json` | 3 GB, 10 seconds per step |
| `random_words.py <lot>` | control: random words in the place of those that moved | `random_*.json` | 3 GB, 10 minutes |
| `own_words.py` | words that the program takes for the model's own, and their direction | `own.json` | a minute |
| `groups_of_rows.py` | rows of step 50 that stand together in one response of another step | `groups_step50.json` | a minute |
| `name_tables.py`, `opens.py` | which response opened which file or ran which command | `table.npz`, `opens.npz` and others | 2 GB, 15 minutes |
| `forecast.py`, `rival_words.py` | the best programs without the weights, for all files and for rare words | `forecast.json`, `word_rival.npz` | 3 GB, 5 minutes each |

`tables.py` is shared by them; what a program may see of the hidden step is decided there. `../other_files.py <folders>` compares step 50 with the files of Python packages on
your own machine; other packages give other numbers than the 10,069 files of the paper.

## Into `data/lost_step`

`python make_data.py`, `make_fifty.py` and `make_files.py`, in this order, one minute in all. They also read

- `WORK/uploads/commits_run1.txt` and `commits_run2.txt`: the public lists of changes of the two logs (`https://huggingface.co/api/datasets/<name>/commits/main`), one line each: id, time, title;
- `WORK/masks/`: the results on false masks, from [`../lora_runs/masks`](../lora_runs/masks);
- `WORK/blind/`: of the blind test the output of its scoring program (`sealed_result.json`), the name behind every number that the analysts used (`names.json`), the names of their programs before the
  lists were corrected by hand (`programs_alone.json`), and those of both programs on fifteen steps (`two_programs.json`).

**What cannot be made again from here:** the last three files. They rest on the library of the blind test, which we do not publish because it holds commands of the public runs
([`experiments/lost_step_blind`](../../experiments/lost_step_blind)). The programs of the two analysts are in [`experiments/lost_step/two_programs`](../../experiments/lost_step/two_programs).

## Words

The older programs say *answer* for response, *question* or *ask* for prompt, *pay* or *mark* for the reward in the log, *save* for checkpoint, *fine* for penalty, *push* for the change that a response
causes, *held* or *in view* for a word that stood before the last trained token of a response. Run 1 and run 2 are the first and the second Repair-30B run.

## What was tested

These files are cleaned copies of the programs that we used, some of them joined or made faster. Without network we ran on our old working files:

- `make_data.py`, `make_fifty.py`, `make_files.py`: they write the files of `data/lost_step`, byte for byte.
- `holders.py`, `repair32b_view.py`, `imitation_view.py`, `single_words.py`, `groups_of_rows.py`, `judge.py`, `own_words.py`, `name_tables.py`, `opens.py`: the same output as the old programs. `random_words.py`: on four steps. `find_and_name.py`:
  on three steps, the lost one among them. `text_library.py`, `forecast.py` and `rival_words.py`: the same names, words and picks, except for one long command that had been cut to another length.
- `dates_of_rows.py`: the same likelihoods to ten digits. `hide_a_step.py` is a faster version of the dating rule in `find_and_name.py`; it names the same step in all 449 cases with a date.
- `library.py`, `held_words.py`, `moved_rows.py count` and `open_bet.py`: on invented logs and matrices, because the original files are not on our disk any more. The downloads in `public.py` and the parts `keep`, `other_steps` and `tasks` were not run again
  after cleaning.
