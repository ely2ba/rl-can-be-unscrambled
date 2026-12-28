# Blind reconstruction of eight hidden steps, analyst A

Answers: `answers.json` (long form) and `case_NN.json` (form of rules.md), sealed in `answers.sha256` on 25 December 2026, 02:43 UTC. Nobody has scored them yet; every number below comes from steps whose log I have.

## 1 Bad news first
- **The exact command of a search can hardly be read.** On 80 fresh practice steps, commands stated at 0.53 were provably right in 42 %, open in 31 %, wrong in 27 %. All searches therefore stand between 0.30 and 0.78.
- **I state no direction for the run "mean".** The summed movement of a response's own words gave the right direction in 64 % of cases, 73 to 82 % at the sizes found here, 96 % only for much stronger movement. The two directions I state
  are in "maxrl", where every trained response is above the average anyway. My answers are no evidence that directions can be read.
- **Word groups are weak.** Groups formed by meaning alone were right in 5 of 21 blind tries. I name 13 groups, none above 0.78, and none in cases 01 and 09.
- **About half of the rows (44 to 56 % per case) have no named source:** words of the prompts, own words, outputs that no other step shows.
- **The practice truth is not the full log.** The case folders hold token sets, not texts. "Proved" below means: the named file explains tokens of a trained response that no other text shown by this response explains, or the text is shown by this step
  only. "Open": one trained response had all tokens of a text of this file in view, but its other texts explain them, too.
- **Popular files are right by chance.** The 133 names at 0.8 and more would also hold in another step of the same run in 6 % (strict) to 10 % (loose) of cases; pandas/core/generic.py and numpy/lib/function_base.py in most steps.
- **Corrections by hand.** About 120 entries (path variants, commands that print one file, main files of a known problem) override the calibrated table; each has its reason in `assemble.py`. As a set they were not tested.

## 2 Method
1. **Rows.** Judged are tokens without a trained view in the other logged steps of the interval and without one in the three steps before it. Of 91,153 rows that had never moved before (case 06), 18 moved, all by 10 and more numbers and none by 1 to 9;
   small changes occur only in rows with a history. Pushed = 2 and more numbers in a row that never moved, 7 and more (and clearly more than older pushes can leave) in one with a history. For steps right before a checkpoint both intervals count.
2. **Weight of a row.** log(chance to move if in view / base rate). The base rate depends on how often this row moved in the other intervals of the run (from 0.0004 to about 0.08 per step). Tokens of a text that stood still count against it.
3. **Clock.** Exact bf16 intervals at three checkpoints, one push, momentum 0.9: likelihood of every number of updates before the checkpoint. All rows of a text must share one of the four updates.
4. **Texts.** Greedy: the library text with the most evidence, take its rows out, repeat. Then for each group of rows all files and commands that explain it, and how many library texts of each show it.
5. **Second pass with files only**, because long search outputs can hide opened files.
6. **Confidence** from tables made on 72 practice steps (rows in the group, number of texts that show them, share of the named file), then the corrections by hand.
7. **Words.** Only words that a script of the model holds together or that belong together very tightly, all pushed at one update. Tokens that begin with a tab or hold quotes or line breaks are left out: they come from the display, not from the model.

## 3 Practice
Every logged step of the interval was treated as lost; the library lost every text that only this step shows (as far as my folders tell).
| test | result |
|---|---|
| clock, 4,719 rows with one known step | right step 72 %; sharply dated rows (3 units over any other step) 2,304 of 2,410 right (96 %) |
| repository of named files against the other texts of the response | 89 % at the weakest scores (6 to 8), 94 % (8 to 10), 98 % and more above 10 |
| fresh steps (80, rule fixed before, no clock, nothing by hand): 1,406 names at 0.8 and more | proved 85 %, open 12 %, not covered 3 %; 4 to 32 such names per step (middle 17.5), at least one proved in 80 of 80 steps |
| files stated 0.9 and more (mean 0.94) | proved 93 %, open 5 %, not covered 1 % |
| files stated 0.8 to 0.9 (0.85) | proved 72 %, open 22 %, not covered 6 % |
| files stated 0.65 to 0.8 (0.74) | proved 58 %, open 30 %, not covered 11 % |
| commands stated 0.65 to 0.8 (0.70) | proved 52 %, open 29 %, not covered 20 % |
| same file at two paths, difference of evidence under 0.5 / 0.5 to 1.5 / over 3 | first choice proved against twin proved: 22 to 9 % / 38 to 6 % / 82 to 0 % |
| files behind a command, 20 and more units, nothing still | 10 of 14 proved, 3 open, 1 wrong; with tokens still mostly wrong |
| word sets from scripts of the model shown by 3 and more texts | right in 18 of 22 ("maxrl") and 6 of 10 ("mean") |

## 4 The hidden steps
| case | run, step | unexplained rows (without / with older views) | sharply dated, of these in the hidden step | names, at 0.8 and more | word groups |
|---|---|---|---|---|---|
| 01 | maxrl 108 | 229 / 395 | 127, 127 | 30, 13 | 0 |
| 06 | mean 165 | 189 / 266 | 58, 58 | 13, 6 | 1 |
| 07 | maxrl 84 | 601 / 862 | 170, 170 | 39, 22 | 3 |
| 08 | mean 118 | 366 / 518 | 140, 140 | 25, 14 | 2 |
| 09 | mean 94 | 281 / 402 | 72, 72 | 31, 13 | 0 |
| 12 | mean 140 | 279 / 407 | 184, 183 | 36, 22 | 3 |
| 13 | maxrl 20 | 308 / 506 | 183, 183 | 33, 20 | 3 |
| 16 | maxrl 56 | 478 / 697 | 237, 235 | 34, 23 | 1 |
- The clock dates over all updates of the interval and beyond; it is not told the hidden step. 1,168 of 1,171 sharply dated rows fall on it. This speaks against a lucky case more than any single name.
- **Rows of one file share one update.** Search repeated without the clock (after sealing, answers unchanged): 47 files with three and more surely dated rows; 300 of their 306 rows (98 %) lie on the file's common update, 54 % if the updates are
  shuffled within the case (at most 60 % in 200 tries). Example: 22 of 22 dated rows of pandas' plotting core on the third update of step 108.
- **Restart:** none claimed. First moves and written rows grow smoothly at all checkpoints beside my steps; the only drop in either run is the known one after step 50. A restart that restored everything would leave no trace.
- Outputs of programs (installations, test runs, a web page) are described in `answers.json` outside the names, because the rules accept only the identical text there.

## 5 What I used
Case folder, library and token table for the names. The logs of my other seven cases only for practice and for the chance level; no name rests on them. From rows8: report, plans, programs and logs (method). Not opened: truth.enc, score.py, seals.txt,
the folders of the other analyst. The colleague's logs name outputs of a few logged steps of the first run (42, 48, 49, 60, 61, 97, 110, 121, 139, 142, 147, 151); none is a hidden step of mine.

## 6 Own mistakes
First threshold let leftovers of old pushes in (case 01: 19 rows). First word groups held display tokens. Correction patterns first hit copies of files in `.venv`; found in the review. One search output in case 01 hid two opened files until the second pass.

## 7 Files
core.py, hidden2.py, cands.py, final1.py, table.py, assemble.py, finalize.py, check.py (answers) | clock.py, sharpcal.py (clock) | cover.py, practice2.py to practice4.py, support_cal.py, support_cmd.py, filesonly.py, rehearsal.py (practice) | madecal2.py,
groupsign.py, groupsign2.py, checkwords.py (words) | restart.py, chance3.py, coherence2.py.
