# Sixteen hidden training steps, read blind

**The question.** The log of one training step is missing. Can somebody who has only the checkpoints and the rest of the log name the
files that the responses of this step had opened? And do the stated confidences hold?

**The set-up.** We took sixteen steps whose logs exist, eight from each of the two Repair-30B runs, drawn by lot. Their logs went into an
encrypted file. Two analysts got eight steps each: the logs of the 20 steps before and after, the movements of the rows of both
matrices at every checkpoint, and a library of the tool outputs of all other steps. They wrote what a trained response of the hidden
step had read, with a confidence for every name. The analysts were language-model agents, and so were the one that prepared the test and the
one that scored it. Section 4.2 and Appendix E of the paper; short version: Section 2 and Appendix B.

**The result.** Of 267 files named with a confidence of at least 80%, a trained response of the step had opened 253 (95%). By chance, that is
in the other hidden steps of the same run, 8% would have been right. Every step had at least four right names. Of all 538 names, those
stated with 95% or more were right in 97% of cases, with 80% to 95% in 93%, with 50% to 80% in 77%, and with less in 43%.

## The order of events (25 December 2026, UTC)

| time | what | how it can be checked |
|---|---|---|
| 01:21:05 | rules, scoring program, encrypted logs, library and all case folders fixed by checksum: [`seals.txt`](seals.txt) | `SHA256SUMS` |
| 02:03:33 | analyst B writes down the method, before the first hidden step | `analyst_B/method.txt`, in `analyst_B/answers.sha256` |
| 02:41:02 | answers of analyst B fixed by checksum | `analyst_B/answers.sha256` |
| 02:43:25 | answers of analyst A fixed by checksum | `analyst_A/answers.sha256` |
| 02:47 | the encrypted file is opened, the sealed program scores: `sealed_result.json` | file times on our machine only |
| 03:19:24 | rules, list of checksums and report committed | commit `1a6a51c` of our private repository |

So until 03:19 these seals lay on our own machine and nowhere else. An outsider has to take our word for the times. The answers themselves can
be checked against the public logs of the sixteen steps.

## What is here

| file | what it is |
|---|---|
| `rules.md`, `score.py` | the rules and the program that applies them |
| `seals.txt`, `SHA256SUMS` | the list as it was written, and its eight files in the form that `sha256sum -c` reads |
| `how_to_read.txt`, `load.py`, `tokens.json.gz` | what the analysts were told, the reader for the case folders, the words of the model's list (from the Qwen3 tokenizer, Apache License 2.0) |
| `analyst_A/`, `analyst_B/` | their answers: `case_NN.json` in the form that the rules demand, `answers.json` with explanations, `report.md` |
| `sealed_result.json` | the output of `score.py`: verdict, confidence and level of chance of all 538 names |

    sha256sum -c --ignore-missing SHA256SUMS            5 of 8
    cd analyst_A && sha256sum -c answers.sha256         9 of 9
    cd analyst_B && sha256sum -c answers.sha256         11 of 11
    python check.py lost_step                           in the main folder: counts every name again

`check.py` compares the names and confidences with the sealed answers one by one. Then it looks up in
[`data/lost_step/opened_files.npz`](../../data/lost_step) whether a trained response had opened the file. For the 267 names the
verdicts are those of the sealed program.

**Four things in the list are not here.** `truth.enc` (26 MB) holds the logs of the sixteen steps with their texts, which are not ours to
publish; the originals are public. `library.npz` and `library_names.json.gz` hold the words, paths and commands of 293,960 tool outputs of
the public runs. The sixteen case folders (269 MB) were made from the same logs and from the public checkpoints; `how_to_read.txt`
says what each file holds. An answer names a text by its number in the library; `data/lost_step/blind_16_steps.json` gives the file
behind each number.

## The sixteen steps

Names with a confidence of at least 80%. "On the screen" means: not opened, but its text came up in another way.

| case | run, step | steps to the next checkpoint | analyst | named | right | on the screen | wrong |
|---|---|---|---|---|---|---|---|
| 14 | first, 30 | 0 | B | 15 | 13 | 2 | 0 |
| 11 | first, 79 | 1 | B | 28 | 27 | 1 | 0 |
| 09 | first, 94 | 6 | A | 13 | 13 | 0 | 0 |
| 08 | first, 118 | 2 | A | 14 | 14 | 0 | 0 |
| 12 | first, 140 | 0 | A | 22 | 20 | 1 | 1 |
| 03 | first, 141 | 9 | B | 10 | 10 | 0 | 0 |
| 06 | first, 165 | 5 | A | 6 | 4 | 0 | 2 |
| 02 | first, 186 | 4 | B | 16 | 13 | 0 | 3 |
| 04 | second, 5 | 5 | B | 16 | 16 | 0 | 0 |
| 13 | second, 20 | 0 | A | 20 | 20 | 0 | 0 |
| 05 | second, 49 | 1 | B | 23 | 23 | 0 | 0 |
| 16 | second, 56 | 4 | A | 23 | 22 | 1 | 0 |
| 15 | second, 72 | 8 | B | 14 | 14 | 0 | 0 |
| 07 | second, 84 | 6 | A | 22 | 21 | 1 | 0 |
| 10 | second, 100 | 0 | B | 12 | 12 | 0 | 0 |
| 01 | second, 108 | 2 | A | 13 | 11 | 0 | 2 |

The rules set four conditions: (a) three of four sure names right and at most one in ten by chance, (b) a right one in half of the steps,
(c) 85% of the stated directions right, (d) at most one false restart. All four hold. Two of them say little, see below.

## What weakens the result

- **Directions and restarts were not really tested.** The analysts said only three times whether a group of words had been pushed up or down.
  All three are right, but two belong to the second run, where every trained response is pushed up. No hidden step lies next to a
  restart, and both analysts had been told where the only known restart of the two runs is.
- **Habit goes far.** A program that never sees the weights and names the most usual files is right on 70% of the 267. Among the 167 files
  that fewer than 5% of the other steps opened it is right on 8%, the analysts on 93%. The best program without the weights works
  out the questions of the hidden step from the other run and is right on 85% and 69%. We added these comparisons after the logs were open.
- **Handwork.** The analysts corrected the lists of their programs by hand. Without that, the programs were right on 232 of 259 names (90%).
- **Most of a step stays dark.** No right name touches two thirds of the trained responses. Exact commands were right in 37 of 69 cases.
- **Blindness rests on instructions.** The analysts could have opened the files. The record of their 266 commands shows none that touched the
  encrypted file, a public log or the other analyst's cases, and the password appears in none of them. It stood in a file of the
  program that had started them, on the same machine.
- Analyst B used the logs of the other cases for one flag that can only lower a confidence. The rules had not allowed this; the report says it.

## Words

The files say *answer* for response, *question* for prompt, *push* for the change that a response causes, *save* for checkpoint, *mean* for the
first Repair-30B run and *maxrl* for the second. The *sender of the task* in `rules.md` and the *colleague* in the reports are other agents of this
study. Paths such as `/root/.local/...` in the answers are paths inside the sandboxes of the public runs. The programs of the two analysts are in
[`../lost_step/two_programs`](../lost_step/two_programs), where they read the step that is really lost.
