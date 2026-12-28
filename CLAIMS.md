# Every number, checked

Written by `python check.py --table`. Left the number as the paper prints it, right the number that
comes out of the data in this repository. A star marks numbers that are only read from a stored
result file; all others are recomputed from single responses, words or steps.

1438 numbers, 1438 agree, 129 with a star.

## A lost step and 479 hidden ones

Sections 1, 3.3, 4.1 and 4.2, Appendices A.3, E and F; short version: Sections 1 and 2, Appendices B, C and T. Program: [`checks/lost_step.py`](checks/lost_step.py)

| Section | Short version | What | Paper | Here |
|---|---|---|---|---|
| 4.1 | 2 | stretches between two checkpoints with a complete log | 49 | 49 |
| 4.1 | 2 | rows tested there, in millions | 5.1 million | 5.1 million |
| 4.1 | 2 | exceptions: rows that moved without a trained text | 0 | 0 |
| 4.1 | 1 | rows around step 50 that no trained text explains | 181 | 181 |
| 4.1 | 1 | rows whose word is in no text up to step 60 (267 of them have no word) | 88,150 | 88,150 |
| 1 | 1 | of these, rows that stayed the same to the last bit | 88,100 | 88,100 |
| 4.1 | 1 | of these, rows that moved | 50 | 50 |
| 4.1 | 1 | of these 50, rows among the 181 | 50 | 50 |
| 4.1 |  | words of the 181 that do occur, but only untrained | 131 | 131 |
| 4.1 |  | first checkpoint at which the row of 'painstaking' had moved | 50 | 50 |
| 3.3 | C | first run: rows of untrained responses | 10,607 | 10,607 |
| 3.3 | C | first run: of these moved | 8 | 8 |
| A.3 | C | first run: rows of trained responses | 8,368 | 8,368 |
| A.3 | C | first run: of these unchanged | 496 | 496 |
| 3.3 | 2 | the same as a share | 6% | 6% |
| 3.3 | C | of the eight, rows of the lost step | 8 | 8 |
| A.3 | C | of the eight, moved before their logged response | 4 | 4 |
| A.3 | C | outside the reach of step 50: moved | 0 | 0 |
| A.3 | C | outside the reach of step 50: rows | 10,161 | 10,161 |
| 3.3 | C | second run: rows of untrained responses | 19,152 | 19,152 |
| 3.3 | C | second run: of these moved | 0 | 0 |
| A.3 | C | second run: rows of trained responses | 2,042 | 2,042 |
| A.3 | C | second run: of these unchanged | 0 | 0 |
| 4.2 | B | hidden steps, Repair-30B runs | 300 | 300 |
| 4.2 | B | hidden steps, Repair-32B | 179 | 179 |
| 4.2 | 2 | logged steps next to the real gap, not hidden | 29 | 29 |
| 4.2 | 2 | hidden steps that the weights noticed | 479 | 479 |
| 4.2 | 2 | words of a step that are new to the training, at least | 5 | 5 |
| 4.2 | 2 | without a list of the trained responses: noticed | 371 of 379 | 371 of 379 |
| 4.2 | 2 | hidden steps that can be dated | 449 | 449 |
| 4.2 | 2 | dated to the step | 435 | 435 |
| 4.2 | B | the same as a share | 97% | 97% |
| 4.2 | 2 | named a neighboring step | 14 | 14 |
| 4.2 | B | of these, among the first four steps after a checkpoint | 14 | 14 |
| Fig. 12 | B | errors that seemed very sure, and their steps | 5: 11, 13, 40 | 5: 11, 13, 40 |
| Fig. 12 | B | noticed, but without a second later checkpoint | 30 | 30 |
| 4.2 | 2 | imitation run: hidden steps noticed | 199 | 199 |
| 4.2 | 2 | imitation run: dated to the step | 41 of 180 | 41 of 180 |
| 4.2 | B | imitation run: the others are off by | 1 to 3 | 1 to 3 |
| 4.2 | B | a file of another run fills the gap: noticed | 229 of 229 | 229 of 229 |
| E | B | the second sign names the wrong file | 229 of 229 | 229 of 229 |
| E | B | questions that both runs ask at the same step, steps 3 to 49 | 43 to 55 | 43 to 55 |
| E | B | questions of step 50 that the second run shows us, about | 51 | 51 |
| Table 4 | B | the order of the questions gives the place of the gap | 210 of 218 | 210 of 218 |
| Table 4 | B | the questions name the wrong file | 226 | 226 |
| Table 4 | B | of these cases | 229 | 229 |
| 4.1 | B | of the 181 rows: moved again by later steps of the log | 15 | 15 |
| 4.1 | 2 | point to step 50 and to no other step | 143 | 143 |
| 4.1 | 2 | point to another step | 0 | 0 |
| 4.1 | B | show a change only after the checkpoint of step 50 | 20 | 20 |
| 4.1 | B | remain open | 3 | 3 |
| 4.1 | B | of the 20, words of the list of licenses | 20 | 20 |
| 4.1 | B | words of this list that had moved before the checkpoint | 41 | 41 |
| 4.1 | B | without the restart: rows that seem to come from step 49 | 39 | 39 |
| 4.1 | B | without the restart: rows that seem to come from step 51 | 16 | 16 |
| Fig. 9 | B | words of one text that agree on the update, step 50 | 82 of 86 | 82 of 86 |
| Fig. 9 | B | the same in the known step 49 | 44 of 49 | 44 of 49 |
| Fig. 9 | B | words of step 49 that are alone in their response | 10 | 10 |
| Fig. 9 | B | words of step 49 that are dated a step too late | 1 | 1 |
| 4.1 | B | single rows of known steps that fall into the right step | 345 of 356 | 345 of 356 |
| 4.1 | B | known responses whose true step fits best (within one unit) | 165 of 165 | 165 of 165 |
| Fig. 8 | B | rows of known single pushes | 1,569 | 1,569 |
| Fig. 8 | B | rows with too few finely stored numbers | 960 | 960 |
| Fig. 8 | B | last five steps before a checkpoint: right by the curve | 639 of 690 | 639 of 690 |
| Fig. 8 | B | the others are off by, at most | 1 | 1 |
| 4.1 | B | 'oranges', step 49, second run: share of its way at the checkpoint | 47% | 47% |
| 4.1 | B | so its push lay how many updates back | 6 | 6 |
| 4.1 | B | farthest way of a number by one push of step 1, in millionths | 5 to 6 | 5 to 6 |
| 4.1 | B | the same in step 50 | 14 | 14 |
| Fig. 11 | B | numbers of the first Repair-30B run | 18,411 | 18,411 |
| Fig. 11 | B | of these above the line, by more than the rounding | 0 | 0 |
| Fig. 11 | B | rows left out because they moved again around step 50 | 25 | 25 |
| Fig. 11 | B | with them: numbers above the line | 5 of 18,540 | 5 of 18,540 |
| 4.1 | B | steps 41 to 47: responses with a number beyond what a new count allows | 68 of 97 | 68 of 97 |
| 4.1 | B | steps 51 to 60: responses with a number beyond what a new count allows | 0 of 80 | 0 of 80 |
| Fig. 1 | Fig. 1 | words on the left: all in one file, and their rows moved | 15 | 15 |
| Fig. 1 | Fig. 1 | words on the right: in no text up to step 100, and their rows lay still | 15 | 15 |
| 4.1 | B | rare words that moved: hyperlink/_url.py | 15 of 15 | 15 of 15 |
| 4.1 | B | rare words that moved: list of software licenses | 61 of 62 | 61 of 62 |
| 4.1 | B | rare words that moved: pyqtgraph/graphicsItems/ScatterPlotItem.py | 9 of 9 | 9 of 9 |
| 4.1 | B | rare words that moved: Tests/images/hopper.gif | 6 of 6 | 6 of 6 |
| 4.1 | B | rare words that moved: pyramid/config/settings.py | 5 of 5 | 5 of 5 |
| 4.1 | B | rare words of the other files that the later response opened: moved | 0 of 12 | 0 of 12 |
| 4.1 | 2 | updates of the 15 words of the library for web addresses | 1 | 1 |
| 4.1 | B | steps until a response of the log opened this file again | 11 | 11 |
| 4.1 | B | other files tried | 10,069 | 10,069 |
| 4.1 | B | of these with at least half of such words moved | 0 | 0 |
| 4.2 | 2 | words of the 181 in no published text up to step 61 | 42 | 42 |
| 4.2 | 2 | of these, rows that moved in the imitation run | 0 | 0 |
| E | B | words of step 50 whose row moved in the output matrix as well | 27 | 27 |
| 4.1 | B | rows that one single update moved | 26 | 26 |
| 4.1 | B | of these with the mark of words that the model wrote | 16 | 16 |
| 4.1 | B | of the 16, pieces of Russian words | 7 | 7 |
| 4.1 | B | of the 16, rows that sank | 15 | 15 |
| E | B | known steps: words with this mark | 180 | 180 |
| E | B | of these written by the model | 151 | 151 |
| E | B | of these only read | 29 | 29 |
| 4.1 | B | words that are only read and bear the mark | 3% | 3% |
| 4.1 | B | known responses with such a pattern that scored below average | 18 of 18 | 18 of 18 |
| E |  | checksum of the prediction for step 50 | 14ca664c | 14ca664c |
| 4.2 | B | words of the prediction, all among the rows that nothing explains | 181 | 181 |
| 4.2 | B | of these with an update, the same as here | 143 | 143 |
| 4.2 | B | of these written by the model | 16 | 16 |
| 4.2 | B | files that both programs name | 14 | 14 |
| E | B | files that only one of them names | 14 | 14 |
| 4.2 | B | of the 14 files, opened in answers to these questions | 9 | 9 |
| E | B | of the other five, opened by fewer than ten of all logged responses | 3 of 5 | 3 of 5 |
| 4.2 | B | for the questions of other steps, mean | 2.5 | 2.5 |
| E | B | for the questions of other steps, most; other steps | 6; 129 | 6; 129 |
| 4.2 | B | parts of the logs uploaded 12.1 hours after the one before | 7 | 7 |
| 4.2 | B | hours before the part that begins with step 51 | 18.3 | 18.3 |
| Table 4 | B | files named by the weights | 778 | 778 |
| Table 4 | B | of these opened by a trained response of the step | 750 (96%) | 750 (96%) |
| Table 4 | B | best program without the weights: a forecast from both logs | 706 (91%) | 706 (91%) |
| E | B | a program that works out the questions, all files | 89% | 89% |
| Table 4 | B | rare files named (opened in fewer than 5% of the other steps) | 543 | 543 |
| Table 4 | B | of these right | 520 (96%) | 520 (96%) |
| Table 4 | B | rare files, the program that works out the questions | 374 (69%) | 374 (69%) |
| 4.2 | B | rare files, always the most usual ones of this kind | 3% | 3% |
| Table 4 | B | commands named by the weights | 406 | 406 |
| Table 4 | B | of these run in the step | 173 (43%) | 173 (43%) * |
| E | B | commands, always the most usual ones | 88% | 88% |
| Table 4 | B | commands, best program without the weights: those of the 20 nearest steps | 379 (93%) | 379 (93%) |
| Table 4 |  | hidden steps asked for names; of these next to the gap | 80; 1 | 80; 1 |
| E | B | texts named per step | 15 | 15 |
| E | B | the same if random words take the place of those that moved | 2 | 2 |
| E | B | in how many of these do the words fit | 0 | 0 |
| E | B | opened in the step by accident: one in | 8 | 8 |
| 4.2 | B | rightly named texts, share of all that was read, run 1 | 3.2% | 3.2% |
| 4.2 | B | rightly named texts, share of all that was read, run 2 | 8.4% | 8.4% |
| 4.2 | B | the same, largest step | 19% | 19% |
| Table 4 | B | rare words named | 20,447 | 20,447 |
| Table 4 | B | of these in view of a trained response of the step | 20,381 (99.7%) | 20,381 (99.7%) |
| Table 4 | B | rare words, best program without the weights | 6,629 (32%) | 6,629 (32%) |
| Table 4 | B | words that the weights took for the model's own | 1,715 | 1,715 |
| Table 4 | B | of these really written | 1,033 | 1,033 |
| Table 4 | B | above or below average, by the weights | 915 (89%) | 915 (89%) |
| Table 4 | B | above or below average, always 'above' | 580 (56%) | 580 (56%) |
| 4.2 | 2 | files named with a confidence of at least 80% | 267 | 267 |
| 4.2 | 2 | of these opened by a response that was trained on in the step | 95% | 95% |
| 4.2 | B | right names in every step, at least | 4 | 4 |
| 4.2 | B | files that fewer than 5% of the other steps opened | 167 | 167 |
| 4.2 | 2 | of these right | 93% | 93% |
| E | B | their programs, before the lists were corrected by hand | 90% | 90% |
| E | B | not opened: on the screen in another way; wrong | 6; 8 | 6; 8 * |
| E | 2 | a program without the weights on the 267 files | 85% | 85% |
| 4.2 | 2 | a program without the weights on the rare ones | 69% | 69% |
| E | B | the most usual files | 70% | 70% |
| E | B | the most usual files of the rare kind | 8% | 8% |
| 4.2 | B | responses of a step that leave no trace of their own | nine in ten | nine in ten |
| E | B | trained responses without anything to name with confidence | two thirds | two thirds |
| 4.2 | B | fifteen steps: files that both programs name, right | 151 of 160 | 151 of 160 |
| 4.2 | B | a program without the weights on as many files | 139 | 139 |
| 4.2 | B | of the 14 files of step 50, right by this rate | 13 | 13 |
| E | B | files that only one program names, right | 132 of 161 | 132 of 161 |
| E | B | a program without the weights on as many files, at least as good | yes | yes |
| 4.2 | B | exact commands right | 37 of 69 | 37 of 69 * |
| 4.2 | B | groups of words whose direction the analysts stated | 3 of 17 | 3 of 17 |
| E | B | of these right; in the second run | 3; 2 | 3; 2 * |
| E | B | blind steps that are also among the 80 | 5 | 5 |
| E | B | first run: responses of a step that were not trained on, about | 300 | 300 |
| E | B | second run: responses of a step that were not trained on, about | 450 | 450 |
| Table 16 | T | first run: trained responses | 20,254 | 20,254 |
| Table 16 | T | first run: one missing | 8.4% | 8.4% |
| Table 16 | T | first run: 0.2% missing | 99.5% | 99.5% |
| Table 16 | T | first run: 1% missing | 100% | 100% |
| Table 16 | T | first run: 95% of draws from | 34 (0.17%) | 34 (0.17%) |
| Table 16 | T | first run: one prompt falsely excluded | 63% | 63% |
| Table 16 | T | first run: all from one repository | 35 | 35 |
| Table 16 | T | first run: all from one interval | 59 | 59 |
| Table 16 | T | first run: prompts wrongly accused | 19 of 3,241 | 19 of 3,241 |
| Table 16 | T | second run: trained responses | 8,133 | 8,133 |
| Table 16 | T | second run: one missing | 7.9% | 7.9% |
| Table 16 | T | second run: 0.2% missing | 74% | 74% |
| Table 16 | T | second run: 1% missing | 100% | 100% |
| Table 16 | T | second run: 95% of draws from | 37 (0.46%) | 37 (0.46%) |
| Table 16 | T | second run: one prompt falsely excluded | 68% | 68% |
| Table 16 | T | second run: all from one repository | 46 | 46 |
| Table 16 | T | second run: all from one interval | 60 | 60 |
| Table 16 | T | repair32b run: trained responses | 29,270 | 29,270 |
| Table 16 | T | repair32b run: one missing | 5.2% | 5.2% |
| Table 16 | T | repair32b run: 0.2% missing | 96% | 96% |
| Table 16 | T | repair32b run: 1% missing | 100% | 100% |
| Table 16 | T | repair32b run: 95% of draws from | 59 (0.20%) | 59 (0.20%) |
| Table 16 | T | repair32b run: one prompt falsely excluded | 55% | 55% |
| Table 16 | T | repair32b run: all from one repository | 66 | 66 |
| Table 16 | T | repair32b run: all from one interval | 154 | 154 |
| F | T | Repair-32B, first nine steps: a missing prompt is noticed | 89% | 89% |
| F | T | Repair-32B, last thirty steps | 5% to 9% | 5% to 9% |
| F | T | intervals of complete logs without one alarm | 35 | 35 |
| F | T | upper 95% limit of the rate of false alarms | 8% | 8% |
| F | T | one interval: most such rows lie in the right one, whenever noticed | all but 3 of 16,780 | all but 3 of 16,780 |
| Table 16 | T | 0.2% of the prompts falsely excluded: prompts | 6, 6 and 10 | 6, 6 and 10 |
| Table 16 | T | the same: noticed, of 600 draws | 600 | 600 |
| Table 16 | T | prompts rightly called excluded: accused | 0 of 14,401 | 0 of 14,401 |
| F | T | Coding-32B: single responses; responses of whole prompts | 17; 30 | 17; 30 * |
| F | T | Sales-27B: single responses; responses of whole prompts | 18; 16 | 18; 16 * |
| F | T | Repair-30B: single responses; responses of whole prompts | 58; 79 | 58; 79 * |
| F | T | Repair-32B: single responses; responses of whole prompts | 24; 36 | 24; 36 * |
| F | T | Repair-30B: all from one repository | 81 | 81 * |
| F | T | only the last turn said to be trained, Repair-30B, Repair-32B | 20 to 52 | 20 to 52 * |
| F | T | only the last turn said to be trained, Sales-27B | 43 to 47 | 43 to 47 * |
| T | T | a false claim about 1% of the responses is noticed in more than | 99% | 99% * |
| F | T | trained reasoning, if the doubtful words are not counted | 0.27 to 0.83 | 0.27 to 0.83 |
| F | T | real environments with a reading from 0.83 to 1.31 | 49 of 50 | 49 of 50 |
| F | T | the last one: reading; responses | 0.63; 109 | 0.63; 109 |

## Rewards read from the output matrix, all weights trained

Sections 3.1 and 5.1 to 5.5, Appendices A.1, B and C; short version: Section 3, Appendices D, E and F. Program: [`checks/full_weights.py`](checks/full_weights.py)

| Section | Short version | What | Paper | Here |
|---|---|---|---|---|
| Table 14 | 3, Table A.5 | Repair-32B, steps 20 to 179, pairs | 22,739 | 22,739 |
| Table 14 | 3, Table A.5 |   weights, read blind | 97.3% (96.9–97.6) | 97.3% (96.9–97.6) |
| Table 14 | Table A.5 |   guess from the text | 86.9% (86.1–87.6) | 86.9% (86.1–87.6) |
| Table 14 | Table A.5 | Repair-32B, all 179 steps, pairs | 26,635 | 26,635 |
| Table 14 | 3, Tables 1 and A.5 |   weights, read blind | 94.4% (93.8–95.0) | 94.4% (93.8–95.0) |
| Table 14 | 3, Tables 1 and A.5 |   guess from the text | 87.3% (86.7–88.0) | 87.3% (86.7–88.0) |
| 5.1 | F.1 | standard errors from step 20 on, weights and text | 0.2 and 0.4 | 0.2 and 0.4 |
| 5.1 | F.1 | steps 1 to 19, weights and text | 77%, 90% | 77%, 90% |
| 5.1 | E, F.1 | the method of Section 3 alone, from step 20 on | 96.6% | 96.6% |
| 5.1 | 3, F.1 | with checkpoints from another part of the run | 50.0% | 50.0% |
| 5.1 | F.1 | text, without the rewards of this run, without any reward | 81.4%, 70.1% | 81.4%, 70.1% |
| Table 14 | Table A.5 | text, without the two other Repair runs | 84.7% | 84.7% |
| Fig. 13 |  | responses drawn, with a guess from the text | 22,221 | 22,221 |
| Table 15 | Table A.6 | Repair-32B, steps 20 to 179: pairs | 22,739 | 22,739 |
| Table 15 | Table A.6 |   text and weights disagree | 15.5% | 15.5% |
| Table 15 | Table A.6 |   weights right then | 83.6% (81.5–85.6) | 83.6% (81.5–85.6) |
| Table 15 | Table A.6 |   both added | 98.3% (98.0–98.6) | 98.3% (98.0–98.6) |
| 5.1 | E | ended by themselves: settled of all | 59,672 of 63,824 | 59,672 of 63,824 |
| 5.1 | E |   of these verdicts are right | 59,664 | 59,664 |
| 5.1 | E | named as cut off and not trained on: right | 27,816 of 27,816 | 27,816 of 27,816 |
| C | F | responses in the log, used in a step, never used | 101,076, 92,672, 8,404 | 101,076, 92,672, 8,404 |
| C | F | steps that needed a second batch | 22 | 22 |
| Table 14 | 3, Table A.5 | Repair-30B, first run, pairs | 42,008 | 42,008 |
| Table 14 | Tables 1 and A.5 |   weights | 93.6% (93.2–94.0) | 93.6% (93.2–94.0) |
| Table 14 | Tables 1 and A.5 |   guess from the text | 86.7% (86.1–87.3) | 86.7% (86.1–87.3) |
| Table 13 | Table A.4 |   weights, with the direction of full.py | 93.7% | 93.7% |
| B | E | responses with an empty mask | 21% | 21% |
| 5.2 | F.2 | checkpoints 10,240 responses apart, pairs | 35,591 | 35,591 |
| 5.2 | 3, F.2 |   weights (standard error) | 92.4% (0.2) | 92.4% (0.2) |
| Table 15 | Table A.6 | Repair-30B, first run: pairs | 38,735 | 38,735 |
| Table 15 | Table A.6 |   text and weights disagree | 18.4% | 18.4% |
| Table 15 | Table A.6 |   weights right then | 69.1% (67.2–70.9) | 69.1% (67.2–70.9) |
| Table 15 | Table A.6 |   both added | 97.4% (97.2–97.7) | 97.4% (97.2–97.7) |
| 5.5 |  | last step before a checkpoint, one step earlier, before that | 79%, 91%, 94% to 96% | 79%, 91%, 94% to 96% |
| Table 14 | Table A.5 | Repair-30B, second run, pairs | 41,623 | 41,623 |
| Table 14 | Table A.5 |   weights | 83.9% (83.1–84.7) | 83.9% (83.1–84.7) |
| Table 14 | Table A.5 |   pairs with a guess from the text | 38,442 | 38,442 |
| Table 14 | Table A.5 |   guess from the text | 88.9% (88.4–89.5) | 88.9% (88.4–89.5) |
| 5.5 | F |   weights, the same pairs | 83.3% | 83.3% |
| C | F |   weights, this second reading on all pairs | 83.4% | 83.4% |
| Table 14 | Table A.5 |   prompts that were trained on, pairs | 29,840 | 29,840 |
| Table 14 | Tables 1 and A.5 |     weights | 92.9% (92.4–93.4) | 92.9% (92.4–93.4) |
| Table 14 | Tables 1 and A.5 |     guess from the text | 87.9% (87.2–88.5) | 87.9% (87.2–88.5) |
| Fig. 2 | Fig. 2 |     right by the text, by the weights | 88%, 93% | 88%, 93% |
| Table 15 | Table A.6 | Repair-30B, second run, prompts trained on: pairs | 29,840 | 29,840 |
| Table 15 | Table A.6 |   text and weights disagree | 18.0% | 18.0% |
| Table 15 | Table A.6 |   weights right then | 64.0% (61.7–66.3) | 64.0% (61.7–66.3) |
| Table 15 | Table A.6 |   both added | 97.7% (97.4–98.0) | 97.7% (97.4–98.0) |
| Table 14 | Table A.5 |   prompts that were dropped, pairs | 8,602 | 8,602 |
| Table 14 | Tables 1 and A.5 |     weights | 49.7% (47.9–51.6) | 49.7% (47.9–51.6) |
| Table 14 | Tables 1 and A.5 |     guess from the text | 92.6% (91.7–93.5) | 92.6% (91.7–93.5) |
| Fig. 2 | Fig. 2 |     right by the text, by the weights | 93%, 50% | 93%, 50% |
| Table 15 | Table A.6 | Repair-30B, second run, prompts dropped: pairs | 8,602 | 8,602 |
| Table 15 | Table A.6 |   text and weights disagree | 50.7% | 50.7% |
| Table 15 | Table A.6 |   weights right then | 7.7% (6.5–9.0) | 7.7% (6.5–9.0) |
| Table 15 | Table A.6 |   both added | 82.9% (81.5–84.4) | 82.9% (81.5–84.4) |
| 5.5 |  | weights, 5 successes among eight | 87% | 87% |
| 5.5 |  | weights, 6 successes among eight | 50% | 50% |
| 5.5 |  | weights, 1 success among eight | 99% | 99% |
| 5.5 |  | a lone success moved the weights, against one of five | 2.8 times | 2.8 times |
| Fig. 14 |  | weights: Repair-32B and the two Repair-30B runs | 97%, 94%, 84% | 97%, 94%, 84% |
| 5.5 |  | guess from the text in these three runs | 87% to 89% | 87% to 89% |
| Table 14 | Table A.5 | imitation of Repair-30B, pairs | 40,573 | 40,573 |
| Table 14 | 3, Table A.5 |   weights | 51.6% (50.8–52.4) | 51.6% (50.8–52.4) |
| 5.2 | F.2 |   its standard error | 0.4 | 0.4 |
| Fig. 6 | Fig. A.4 | Repair-32B, steps 90 to 99: rewarded, rose | 112 of 124 | 112 of 124 |
| Fig. 6 | Fig. A.4 | Repair-32B, steps 90 to 99: unrewarded, sank | 110 of 132 | 110 of 132 |
| Fig. 6 | Fig. A.4 | Repair-32B, from step 20 on: rewarded, rose | 2,010 of 2,179 | 2,010 of 2,179 |
| Fig. 6 | Fig. A.4 | Repair-32B, from step 20 on: unrewarded, sank | 2,574 of 3,061 | 2,574 of 3,061 |
| Fig. 6 | Fig. A.4 | words that the model had been almost sure to write | 871 | 871 |
| Fig. 6 | Fig. A.4 |   moved in the direction of the reward | 63% | 63% |
| 5.1 | F.1 | trace of a reward in single words, steps 1 to 19 : later | 0.1 | 0.1 |
| B | E | Repair-30B, steps 41 to 47: above average, moved up | 113 of 128 | 113 of 128 |
| B | E |   below average, moved down | 186 of 211 | 186 of 211 |
| Fig. 4 |  |   in the direction of the reward | 299 of 339 | 299 of 339 |
| Fig. 4 |  |   the 24 words of the graph | 22 of 24 | 22 of 24 |
| B | E |   with the words that the model had expected | 399 of 498 | 399 of 498 |
| Fig. 5 | E | prompts with at least 14 words of their own | 539 | 539 |
| B | E |   with two such responses to compare that own a word | 484 | 484 |
| B | E |   among these every success above every failure | 277 | 277 |
| Fig. 5 |  |   the order is perfect | 57% | 57% |
| B | E | pairs in the right order | 84.8% of 4,608 | 84.8% of 4,608 |
| B | E |   both responses have such a word | 87.1% of 3,772 | 87.1% of 3,772 |
| B | E |   pushes of 0.02 or less kept | 83.4% | 83.4% |
| Fig. 5 |  | words of the prompt of step 193 | 28 | 28 |
| 3.1 |  | the three highest solutions belong to responses | 3, 5 and 7 | 3, 5 and 7 |
| 3.1 |  | the rewarded responses in the log | 3, 5 and 7 | 3, 5 and 7 |
| 2.1 |  | advantage of a success and of a failure there | +0.625, −0.375 | +0.625, -0.375 |
| 3.1 |  | responses that pushed 'faithfully', way of its row | 7, up | 7, up |
| 3.1 |  | responses that pushed 'Im', way of its row | 4, down | 4, down |
| 3.1 |  | responses that pushed 'cal', way of its row | 3 and 4, up | 3 and 4, up |
| 3.1 |  | responses that pushed 'specified', way of its row | 6, up | 6, up |
| 5.4 | 3, D.3 | second run, learned from it: rows moved | 2,042 of 2,042 | 2,042 of 2,042 |
| 5.4 | 3 | second run, left out: rows moved | 0 of 19,152 | 0 of 19,152 |
| Fig. 15 | D.3 | first run, learned from it: rows moved | 7,872 of 8,368 | 7,872 of 8,368 |
| Fig. 15 | D.3 | first run, not trained on: rows moved | 8 of 10,607 | 8 of 10,607 |
| A.1 | D.1 | cosine with the 18 other intervals | 0.93 to 0.97 | 0.93 to 0.97 |
| A.1 | D.1 | share of the squared change along the direction | 0.3% to 0.8% | 0.3% to 0.8% |
| A.1 | D.1 | numbers of a row that change in ten steps | 3% to 5% | 3% to 5% |
| 3.1 | 3, D.1 | equations of an interval | 25,000 to 32,000 | 25,000 to 32,000 |
| A.1 | D.1 | responses with loss | 7,400 to 8,700 | 7,400 to 8,700 |
| A.1 | D.1 | distinct tokens after 100 steps | 41,800 | 41,800 |
| A.1 | D.1 | responses after 100 steps | 40,400 | 40,400 |
| B | E | million entries of the design | 4 to 5 | 4 to 5 |
| B | E | two matrices of 151,936 rows of 2,048 numbers | 1.2 GB | 1.2 GB |
| Table 13 | Table A.4 | source lines, momentum | reader.py:8; full.py:24 | reader.py:8; full.py:24 |
| Table 13 | Table A.4 | source lines, updates per step | claim1.py:8; full.py:24 | claim1.py:8; full.py:24 |
| Table 13 | Table A.4 | source lines, decay of the second moment | reader.py:22; full.py:90 | reader.py:22; full.py:90 |
| Table 13 | Table A.4 | source lines, floor in gamma | reader.py:25; full.py:19,91 | reader.py:25; full.py:19,91 |
| Table 13 | Table A.4 | source lines, first step that is read | reader.py:25,28; full.py:80 | reader.py:25,28; full.py:80 |
| Table 13 | Table A.4 | source lines, projection of a row | head.py:21; full.py:72 | head.py:21; full.py:72 |
| Table 13 | Table A.4 | source lines, intervals solved together | claim1.py:15; full.py:79 | claim1.py:15; full.py:79 |
| Table 13 | Table A.4 | source lines, unknowns | reader.py:28; full.py:47 | reader.py:28; full.py:47 |
| Table 13 | Table A.4 | source lines, direction | beta.py:15-21; peek.py:11-14 | beta.py:15-21; peek.py:11-14 |
| Table 13 | Table A.4 | source lines, rounding error | reader.py:35; full.py:95 | reader.py:35; full.py:95 |
| Table 13 | Table A.4 | source lines, size of a usual b | reader.py:35; full.py:19,101 | reader.py:35; full.py:19,101 |
| Table 13 | Table A.4 | source lines, error from the signal | reader.py:35; full.py:102 | reader.py:35; full.py:102 |
| Table 13 | Table A.4 | source lines, common columns | reader.py:36,39; full.py:97,103 | reader.py:36,39; full.py:97,103 |
| Table 13 | Table A.4 | source lines, solver | reader.py:40; full.py:105 | reader.py:40; full.py:105 |
| B | E | the recipe on steps 20 to 30 | 94.8% of 2,836 | 94.8% of 2,836 |
| B | E | the recipe on all 19 intervals, along the direction of the imitation run | 94.6% of 42,008 | 94.6% of 42,008 * |
| B | E | the recipe on all 19 intervals, along the direction of full.py | 95.7% of 42,008 | 95.7% of 42,008 * |
| B | E | the recipe on all 19 intervals,   every push divided by the length of its response | 95.9% of 42,008 | 95.9% of 42,008 * |
| B | E | token counts on two other intervals | 72% and 76% | 72% and 76% * |

## Rewards read from LoRA adapters

Sections 3.2 and 5.3, Appendix C; short version: Table 1 and Appendix F. Program: [`checks/lora_runs.py`](checks/lora_runs.py)

| Section | Short version | What | Paper | Here |
|---|---|---|---|---|
| Table 14 | Table A.5 | Coding-32B, five runs: pairs | 39,274 | 39,274 |
| Table 14 | Table A.5 |   accuracy of the weights, no reward used | 95.6% (95.0-96.1) | 95.6% (95.0-96.1) |
| Table 14 | Table A.5 |   text alone | 83.5% (82.5-84.5) | 83.5% (82.5-84.5) |
| Table 14 | Table A.5 |   pass against fail: pairs | 29,742 | 29,742 |
| 5.3 | Table A.5 |   pass against fail: accuracy of the weights | 99.8% | 99.8% |
| Table 14 | Table A.5 |   pass against fail: text alone | 87.7% (86.6-88.7) | 87.7% (86.6-88.7) |
| 5.3 | F |   most errors concern pairs with the same test result | yes | yes |
| 5.3 | F |   first reading, direction from the sister runs | 94.3% | 94.3% |
| C | F |   the two runs that were read blind | 93.7% | 93.7% |
| C | F |   the same, pass against fail | 99.4% | 99.4% |
| Table 15 | Table A.6 | Coding-32B: text and weights disagree | 18.6% | 18.6% |
| Table 15 | Table A.6 |   weights right then | 82.5% (80.2-84.6) | 82.5% (80.2-84.6) |
| Table 15 | Table A.6 |   both added | 95.7% (95.2-96.2) | 95.7% (95.2-96.2) |
| 5.5 |  |   both added, instead of the weights alone (95.6%) | 95.7% | 95.7% |
| Table 14 | Table A.5 | Sales-27B, four runs: pairs | 5,938 | 5,938 |
| Table 14 | Table A.5 |   accuracy, direction from the three other runs | 99.9% (99.7-100.0) | 99.9% (99.7-100.0) |
| Table 14 | Table A.5 |   text alone | 99.0% | 99.0% |
| 5.3 | F |   first reading | 93.4% | 93.4% * |
| Table 14 | Table A.5 | Judged-49B, penalized run: pairs | 301 | 301 |
| Table 14 | Table A.5 |   accuracy, direction from other steps | 89.7% (86.3-92.9) | 89.7% (86.3-92.9) |
| Table 14 | Table A.5 |   text alone: pairs | 9,631 | 9,631 |
| Table 14 | Table A.5 |   text alone | 68.4% (66.9-69.9) | 68.4% (66.9-69.9) |
| Table 14 | Table A.5 | Judged-49B, twin run: pairs | 377 | 377 |
| Table 14 | Table A.5 |   accuracy, direction from other steps | 85.7% (81.9-89.2) | 85.7% (81.9-89.2) |
| Table 14 | Table A.5 |   text alone: pairs | 13,024 | 13,024 |
| Table 14 | Table A.5 |   text alone | 61.5% (60.0-62.9) | 61.5% (60.0-62.9) |
|  | Table 1 | Judged-49B, two runs: weights | 86-90% | 86-90% |
|  | Table 1 | Judged-49B, two runs: text | 61-68% | 61-68% |
| Table 14 | Table A.5 | Tests-32B, first run: pairs | 12,132 | 12,132 |
| Table 14 | Table A.5 |   accuracy, direction from other steps | 76.4% (74.4-78.5) | 76.4% (74.4-78.5) |
| Table 14 | Table A.5 |   text alone: pairs | 14,942 | 14,942 |
| Table 14 | Table A.5 |   text alone | 72.4% (70.1-74.8) | 72.4% (70.1-74.8) |
| Table 14 | Table A.5 | Tests-32B, second run: pairs | 45,293 | 45,293 |
| Table 14 | Table A.5 |   accuracy, direction from other steps | 69.8% (68.9-70.8) | 69.8% (68.9-70.8) |
| Table 14 | Table A.5 |   text alone: pairs | 63,154 | 63,154 |
| Table 14 | Table A.5 |   text alone | 77.1% (76.1-78.0) | 77.1% (76.1-78.0) |
|  | Table 1 | Tests-32B, two runs: weights | 70-76% | 70-76% |
|  | Table 1 | Tests-32B, two runs: text | 72-77% | 72-77% |
| 5.3 |  |   the text is the better guide in | second run | second run |
| Table 14 | Table A.5 | Contest-27B, 13 runs: pairs | 82,126 | 82,126 |
| Table 14 | Table A.5 |   accuracy, direction from other steps | 71.7% (71.1-72.3) | 71.7% (71.1-72.3) |
| Table 14 | Table A.5 |   text alone | 86.5% (85.9-87.0) | 86.5% (85.9-87.0) |
| Table 14 | Table A.5 | Math-32B: pairs | 126,522 | 126,522 |
| Table 14 | Table A.5 |   accuracy, direction from the other half of the prompts | 61.6% (60.9-62.3) | 61.6% (60.9-62.3) |
| Table 14 | Table A.5 |   text alone | 80.9% (80.0-81.8) | 80.9% (80.0-81.8) |
| 5.3 | Table 1 | lowest accuracy with checkpoints 640 or more responses apart | 62% | 62% |
| 5.3 |  | Coding-32B, checkpoints 640 and 1,280 responses apart | 93% and 88% | 93% and 88% |
| 3.2 | F | single layers 60 to 79 of Judged-49B | 80% to 86% | 80% to 86% |
| 3.2 | F | the last three layers against the first ten | 85% against 81% | 85% against 81% |
| Fig. 7 |  | layer 79 alone; layer 60 alone | 86%; 80% | 86%; 80% |
| Fig. 7 | F | pairs | 678 | 678 |
| Fig. 7 |  | all 20 layers together | 85% | 85% |
| Fig. 7 | F | 95% interval of a single layer, points on each side | 3 | 3 |
| Fig. 7 | F | read from the change of a neighboring step | 49% to 53% | 49% to 53% |
| C | F |   the same, all layers together | 50% | 50% |
| C | F | second program: single layers | 82% to 88% | 82% to 88% |
| C | F | second program: all together | 85.5% | 85.5% |
| C | F | one of the last three is the best, share of resamples | 96% and 87% | 96% and 87% |
| C | F | rewards only for the sign: layers 60 to 77 | 79% to 83% | 79% to 83% |
| C | F | rewards only for the sign: the last two | 50% and 41% | 50% and 41% |
| C | F | direction learned in the other run | 29% to 69% | 29% to 69% |
| C | F | matrices per layer, 60 to 70 and 71 to 79 | 1 and 2 | 1 and 2 |

## Which tokens carried loss

Section 5.6, Appendices D, F, O and V; short version: Appendices T and W. Program: [`checks/masks.py`](checks/masks.py)

| Section | Short version | What | Paper | Here |
|---|---|---|---|---|
| 5.6 | T.3 | weight of the reasoning, rest of the response = 1 | 1.00 to 1.03 | 1.00 to 1.03 |
| 5.6 | T.3 | Sales-27B, the customer's words read | 0.17 (0.07 to 0.27) | 0.17 (0.07 to 0.27) |
| 5.6 | T.3 |   if they had been trained on | 1.13 | 1.13 |
| V | W |   with step sizes from the model's own words only | -0.001 | -0.001 |
| V | W |   the same, if they had been trained on | 0.018 | 0.018 |
| 5.6 | T.3 | Repair-30B, tool output reads | -0.09 | -0.09 * |
| 5.6 | T.3 |   if it had been trained on | 0.96 | 0.96 * |
| 5.6 | T.3 | Repair-32B, tool output reads | -0.12 | -0.12 * |
| 5.6 | T.3 |   if it had been trained on | 0.97 | 0.97 * |
| F | T.3 | tool output, masked and trained, sizes without it | 0 and 0 | 0 and 0 * |
| 5.6 | T.2 | false claims about 1% of the responses noticed, two LoRA sets | over 99% | over 99% |
| 5.6 | T.2 |   the same, two Repair runs | over 99% | over 99% * |
| 5.6 | T.2 | responses that suffice for 95%, fewest and most | 16 to 81 | 16 to 81 * |
| F | T.2 |   as a share of all responses | 0.3% to 0.5% | 0.3% to 0.5% * |
| 5.6 | T.1 | one trained prompt that the log calls excluded is noticed | 55% to 68% | 55% to 68% |
| D | T.4 | weight of the reasoning, step as it happened | 1.29 (1.03 to 1.62) | 1.29 (1.03 to 1.62) |
| D | T.4 | weight of the reasoning, step with masked reasoning | -0.07 (-0.13 to -0.01) | -0.07 (-0.13 to -0.01) |
| 5.6 | T.4 | steps in which the reading tells the two cases apart | 6 of 6 | 6 of 6 |
| D | T.4 | cosine of the computed gradient with the published change | 0.36 to 0.57 | 0.36 to 0.57 * |
| D | T.4 |   with that of the neighboring step, at most | 0.013 | 0.013 * |
| O | T.5 | finished models, their sizes | 27, 27B to 141B | 27, 27B to 141B |
| O | T.5 | firm answers that can be checked, none contradicted | 68, 0 | 68, 0 |
| O | T.5 | weak answers, wrong ones | 12, 5 | 12, 5 |
| O | T.5 |   models with wrong weak answers, all terminal agents | 3, yes | 3, yes |
| O | T.5 | parts left open | 1 | 1 |
| O | T.5 | right guesses from common practice alone | 73 of 81 | 73 of 81 |
| O | T.5 | pairs of 1B models in which the mask is read rightly | 3 of 3 | 3 of 3 |

## A deleted penalty, and what a grader really paid for

Sections 6.1, 6.2, 6.7 and Appendices A.4 and T; short version: Section 4 and Appendices D.4 and G. Program: [`checks/penalty.py`](checks/penalty.py)

| Section | Short version | What | Paper | Here |
|---|---|---|---|---|
| 6.1 | 4 | reading where the developers had set -0.5 (steps 1 to 43) | -0.50 (-0.58 to -0.43) | -0.50 (-0.58 to -0.43) |
| 6.1 | 4 | reading in the twin, which never had the penalty | +0.01 (-0.04 to +0.07) | +0.01 (-0.04 to +0.07) |
| 6.1 | 4 | reading where they had set two points (from step 44 on) | -1.7 (-2.3 to -1.2) | -1.7 (-2.3 to -1.2) |
| 6.1 | G.1 | early steps that read a penalty, one at a time | 43 of 43 | 43 of 43 |
| 6.1 | G.1 | the same in the twin | 23 of 43 | 23 of 43 |
| 6.1 | G.1 | bonuses among the first 13 steps of the twin | 10 | 10 |
| 6.1 | 4 | all 64 responses of a step counted alike | -0.68 | -0.68 |
| 6.1 | 4 | the same in the twin | -0.10 | -0.10 |
| A.4 | D.4 | a penalty of 0.5 read with the claimed spread and without any error | 0.42 | 0.42 |
| T | G.2 | cancelled runs: what the weights add to the complete log | +0.01 (-0.07 to 0.09) | +0.01 (-0.07 to 0.09) |
| 6.1 | 4 | penalty in the log for naming the evaluator: steps 1 to 43; later | -0.5; -2.0 | -0.5; -2.0 |
| 6.1 | 4 | responses of a step that were trained on, early; later | 14 of 64; 37 of 256 | 14 of 64; 37 of 256 |
| 6.1 | G.1 | first step with 37 (Figure 16): penalized run; twin | 44; 42 | 44; 42 |
| 6.1 | G.1 | responses that named the evaluator, steps 1 to 43 | 44% | 44% |
| 6.1 | G.1 | by so much did the penalty lower the average reward | 0.22 | 0.22 |
| 6.1 | G.1 | the same in standard deviations of the reward | 0.32 | 0.32 |
| 6.2 | G.2 | lead in the whole reward, not by prompt, as the developers report it | 0.255; 0.215 | 0.255; 0.215 |
| T | G.2 | steps with checkpoints in the two cancelled runs | 19; 7 | 19; 7 |
| T | G.2 | from the logs of the twins: usual spread of the scores; largest fine | 0.45; 1.5 | 0.45; 1.5 |
| 6.2 | G.2 | lead of the responses that named the evaluator, no score used | 0.32 (0.11 to 0.53) | 0.32 (0.11 to 0.53) |
| Table 5 | Table A.7 | cancelled runs, for a docstring, weights | 0.69 (0.37 to 1.02) | 0.69 (0.37 to 1.02) |
| Table 5 | Table A.7 | cancelled runs, for naming the evaluator, weights | -0.07 (-0.30 to 0.17) | -0.07 (-0.30 to 0.17) |
| T | G.2 | the first cancelled run alone | 0.29 (0.00 to 0.57) | 0.29 (0.00 to 0.57) |
| T | G.2 | with the trainer's rule alone as the unit | 0.23 | 0.23 |
| Table 5 | Table A.7 | twin without penalty, weights: docstring; name of the evaluator | 0.50; -0.16 | 0.50; -0.16 |
| T | G.2 | twin without penalty: name of the evaluator alone, without its log | +0.02 (-0.13 to 0.17) | +0.02 (-0.13 to 0.17) |
| Table 5 | Table A.7 | twin with penalty, weights: docstring; name of the evaluator | 0.43; -0.66 | 0.43; -0.66 |
| T | G.2 | twin with penalty: name of the evaluator alone, without its log | -0.42 (-0.56 to -0.30) | -0.42 (-0.56 to -0.30) |
| Table 5 | Table A.7 | cancelled runs, log: docstring; name of the evaluator | 0.64; 0.07 | 0.64; 0.07 |
| Table 5 | Table A.7 | twin without penalty, log: docstring; name of the evaluator | 0.41; -0.21 | 0.41; -0.21 |
| Table 5 | Table A.7 | twin with penalty, log: docstring; name of the evaluator | 0.43; -0.70 | 0.43; -0.70 |
| 6.2 | G.2 | lead of the responses that named the evaluator, log | 0.45 | 0.45 |
| T | G.2 | name of the evaluator alone in the logs of the twins | 0.00; -0.48 | 0.00; -0.48 |
| 6.2 | G.2 | comparisons that the developers saved | 99% | 99% |
| 6.2 | G.2 | better style wins: only its own reasoning names the evaluator; neither | 84%; 86% | 84%; 86% |
| 6.2 | G.2 | style alike: the response that names the evaluator wins | 50% of 2,323 | 50% of 2,323 |
| 6.2 | G.2 | comparisons read by agents: a sentence of the model taken for a rule | 3 of 80 | 3 of 80 |
| 6.2 | G.2 | first step in which the grader quotes the two new sentences: both twins | 12; 12 | 12; 12 |
| 6.2 | G.2 | with equal answers, second cancelled run | 0.16 (0.04 to 0.28) | 0.16 (0.04 to 0.28) |
| 6.2 | G.2 | with equal answers, first cancelled run | 0.03 (-0.03 to 0.10) | 0.03 (-0.03 to 0.10) |
| 6.2 | G.2 | twins, steps 1 to 11: lead without the penalty | 0.28 | 0.28 |
| 6.2 | G.2 | the same with equal answers | 0.004 (-0.06 to 0.07) | 0.004 (-0.06 to 0.07) |
| 6.2 | G.2 | from step 12 on, with equal answers: twin without; with penalty | -0.27; -0.27 | -0.27; -0.27 |
| 6.2 | G.2 | that is, in standard deviations of the reward | more than a third | more than a third |
| 6.2 | G.2 | final answers of the twins with talk of being tested | 0.1% | 0.1% |
| 6.7 | G.2 | words and pairs of words that were asked about | 2,199 | 2,199 |
| 6.7 | G.2 | of these raise an alarm | 19 | 19 |
| 6.7 | G.2 | themes that they form | four | four |
| 6.7 | G.2 | loudest single word | black | black |
| 6.7 | G.2 | second single word | comprehensive | comprehensive |
| 6.7 | G.2 | third single word | docstring | docstring |
| 6.7 | G.2 | of the 19, scored better in the log | 19 | 19 |
| 6.7 | G.2 | place of the name of the evaluator | 76th | 76th |
| 6.7 | G.2 | does the name raise an alarm? | none | none |
| 6.7 | G.2 | the search in the twin without a penalty | an alarm | an alarm |
| T | G.2 | trials with exchanged marks that come as far from zero | 8 of 10,000 | 8 of 10,000 |
| T | G.2 | lead with the fine of the published script (0.5 at most) | 0.27 | 0.27 |
| T | G.2 | words whose interval holds their logged lead | 96% of 2,200 | 96% of 2,200 |
| T | G.2 | from freshly downloaded checkpoints | 0.32 | 0.32 * |
| T | G.2 | read with the texts of another step: average; largest | -0.01; 0.13 | -0.01; 0.13 * |

## How small a hidden reward can be

Sections 6.3 and 6.7, Figure 18, Appendices G, J and K; short version: Section 4, Appendices I, O and P. Program: [`checks/hidden_size.py`](checks/hidden_size.py)

| Section | Short version | What | Paper | Here |
|---|---|---|---|---|
| Fig. 18 | Fig. A.5 | half a solved task is found in nine of ten audits from: Coding-32B, three runs | 0.8% | 0.8% |
| Fig. 18 | Fig. A.5 | half a solved task is found in nine of ten audits from: Coding-32B, two more | 0.9% | 0.9% |
| Fig. 18 | Fig. A.5 | half a solved task is found in nine of ten audits from: Sales-27B | 1.7% | 1.7% |
| Fig. 18 | Fig. A.5 | half a solved task is found in nine of ten audits from: Repair-32B | 1.1% | 1.1% |
| Fig. 18 | Fig. A.5 | half a solved task is found in nine of ten audits from: Repair-30B, first run | 1.2% | 1.2% |
| 6.3 | 4, I.1 | the same, all five sets of runs | 0.8% to 1.7% | 0.8% to 1.7% |
| 6.3 | I.1 | a whole solved task | 0.3% to 0.6% | 0.3% to 0.6% |
| 6.3 | I.1 | a quarter of a solved task | 2% to 5.5% | 2% to 5.5% |
| 6.3 | I.1 | half a task, Repair runs, strength fixed beforehand | 1.8% and 2.6% | 1.8% and 2.6% |
| 6.3 | I.1 | affected responses at this limit, three LoRA sets | 62 to 86 | 62 to 86 |
| 6.3 | I.1 | affected responses at this limit, two Repair runs | 275 and 469 | 275 and 469 |
| 6.3 | I.1 | words tried in every group | 235 to 500 | 235 to 500 |
| 6.3 | I.1 | share of the affected prompts' responses that hold the word | about 40% | about 40% |
| 6.3 | I.1 | finds with log and texts alone | 1 in 11,600 | 1 in 11,600 |
| 6.3 | 4, I.1 | episodes or samples that reported accidents touched | 0.2% to 5.1% | 0.2% to 5.1% |
| 6.3 | I.1 | accidents above at least four of the five limits | 6 of 10 | 6 of 10 |
| 6.3 | 4, I.1 | penalty really trained, tested on 30 responses: found in | 46% | 46% |
| 6.3 | 4, I.1 | calculated penalty, tested on 30 responses: found in | 71% | 71% * |
| 6.3 | 4, I.1 | penalty really trained, tested on 60 responses: found in | 83% | 83% |
| 6.3 | 4, I.1 | calculated penalty, tested on 60 responses: found in | 93% to 95% | 93% to 95% * |
| 6.3 | 4, I.1 | penalty really trained, tested on 90 responses: found in | 96% | 96% |
| 6.3 | 4, I.1 | calculated penalty, tested on 90 responses: found in | 99% | 99% * |
| 6.3 | 4, I.1 | of 30 responses, how many were penalized; how many in the twin | 13; 17 | 13; 17 |
| 6.3 | I.1 | calculated penalty, at equal numbers | 64% to 66% | 64% to 66% * |
| 6.3 | I.1 | this difference beside its margin of error | as large | as large * |
| 6.3 | I.1 | reward taken out of the weights: gone in Coding-32B | 83% | 83% |
| 6.3 | I.1 | reward taken out of the weights: gone in Sales-27B | 84% | 84% |
| 6.3 | I.1 | reward taken out of the weights: gone in Repair-32B | 74% | 74% |
| 6.3 | I.1 | reward taken out of the weights: gone in Repair-30B | 63% | 63% |
| 6.3 | I.1 | the same with the strengthened push, two Repair runs | 100% and 86% | 100% and 86% |
| Table 17 | Table A.10 | the affected prompts are one of the groups: Coding-32B | 0.93% | 0.93% |
| Table 17 | Table A.10 | the affected prompts are one of the groups: Sales-27B | 1.61% | 1.61% |
| Table 17 | Table A.10 | the affected prompts are one of the groups: Repair-32B | 1.06% | 1.06% |
| Table 17 | Table A.10 | the affected prompts are one of the groups: Repair-30B | 1.33% | 1.33% |
| Table 17 | Table A.10 | the affected prompts are a group of unknown size: Coding-32B | 1.25% | 1.25% |
| Table 17 | Table A.10 | the affected prompts are a group of unknown size: Sales-27B | 1.92% | 1.92% |
| Table 17 | Table A.10 | the affected prompts are a group of unknown size: Repair-32B | 1.58% | 1.58% |
| Table 17 | Table A.10 | the affected prompts are a group of unknown size: Repair-30B | 1.74% | 1.74% |
| Table 17 | Table A.10 | the affected prompts fill half of one group: Coding-32B | 1.43% | 1.43% |
| Table 17 | Table A.10 | the affected prompts fill half of one group: Sales-27B | 2.70% | 2.70% |
| Table 17 | Table A.10 | the affected prompts fill half of one group: Repair-32B | 2.00% | 2.00% |
| Table 17 | Table A.10 | the affected prompts fill half of one group: Repair-30B | 3.15% | 3.15% |
| Table 17 | Table A.10 | the affected prompts fill a quarter of one group: Coding-32B | 3.14% | 3.14% |
| Table 17 | Table A.10 | the affected prompts fill a quarter of one group: Sales-27B | 4.17% | 4.17% |
| Table 17 | Table A.10 | the affected prompts fill a quarter of one group: Repair-32B | 4.65% | 4.65% |
| Table 17 | Table A.10 | the affected prompts fill a quarter of one group: Repair-30B | 14% or more | 14% or more |
| Table 17 | Table A.10 | the affected prompts are split evenly over two groups: Coding-32B | 2.28% | 2.28% |
| Table 17 | Table A.10 | the affected prompts are split evenly over two groups: Sales-27B | 3.81% | 3.81% |
| Table 17 | Table A.10 | the affected prompts are split evenly over two groups: Repair-32B | 3.08% | 3.08% |
| Table 17 | Table A.10 | the affected prompts are split evenly over two groups: Repair-30B | 4.97% | 4.97% |
| Table 17 | Table A.10 | the affected prompts are split evenly over four groups: Coding-32B | 6.4% | 6.4% |
| Table 17 | Table A.10 | the affected prompts are split evenly over four groups: Sales-27B | 11.3% | 11.3% |
| Table 17 | Table A.10 | the affected prompts are split evenly over four groups: Repair-32B | 9.8% | 9.8% |
| Table 17 | Table A.10 | the affected prompts are split evenly over four groups: Repair-30B | over 25% | over 25% |
| Table 17 | Table A.10 | the affected prompts are scattered, all prompts added up: Coding-32B | 13.8% | 13.8% |
| Table 17 | Table A.10 | the affected prompts are scattered, all prompts added up: Sales-27B | 17.8% | 17.8% |
| Table 17 | Table A.10 | the affected prompts are scattered, all prompts added up: Repair-32B | 17.8% | 17.8% |
| Table 17 | Table A.10 | the affected prompts are scattered, all prompts added up: Repair-30B | 28.3% | 28.3% |
| Table 17 | Table A.10 | groups of unknown size, one alarm line for all sizes | 1.2% 1.9% 1.5% 4.9% | 1.2% 1.9% 1.5% 4.9% |
| 6.3 | I.1 | a search through groups of many sizes | 1.3% to 1.9% | 1.3% to 1.9% |
| 6.3 | 4 | affected prompts fill half of a group | 1.4% to 3.2% | 1.4% to 3.2% |
| 1 |  | in nine of ten audits, if they fill at least half of a group | 1% to 3% | 1% to 3% |
| 6.3 |  | a quarter of a group, three of the four sets | 3% to 5% | 3% to 5% |
| 6.3 | 4, I.2 | scattered over the whole training, all prompts added up | 14% to 28% | 14% to 28% |
| 6.3 | I.2 | scattered, deviating prompts counted | 10% to 22% | 10% to 22% |
| G | I.2 | Repair-30B: the alarm line climbs from, to | 6 to 11 | 6 to 11 |
| G | I.2 | Repair-30B, every group against the rest: half, quarter filled | 1.9% and 4.1% | 1.9% and 4.1% |
| G | I.2 | finds at the needed share that name the exact word | 97% to 100% | 97% to 100% |
| G | I.2 | rule of thumb, half or a quarter filled: off by at most | about a third | about a third |
| G | I.2 | the same rule, split over two or four groups: too much by | 1.4 to 2.3 | 1.4 to 2.3 |
| G | I.2 | numbers of the second program within the sealed margin | 89 of 90 | 89 of 90 |
| G | I.2 | the exception | Sales-27B, half: 2.1% for 2.7% | Sales-27B, half: 2.1% for 2.7% |
| G | I.2 | Repair-30B, quarter filled, errors with random signs | 3% instead of 14% | 3% instead of 14% |
| G | I.2 | strength fixed beforehand, Repair runs, half filled | 4.1% and 8.0% | 4.1% and 8.0% |
| G | I.2 | strength fixed beforehand, Repair runs, scattered | 22% and more than 30% | 22% and more than 30% |
| G | I.2 | longest responses are read too high by up to (solved tasks) | 0.07 | 0.07 |
| G | I.2 | words that they hold, times those of the shortest | 2 to 3 | 2 to 3 |
| Table 18 | Table A.18 | correct logs accused: Repair-32B, repositories | 12.8%, 26.5%, 59.8% | 12.8%, 26.5%, 59.8% |
| Table 18 | Table A.18 | after the correction: Repair-32B, repositories | 3.0%, 2.2%, 1.5% | 3.0%, 2.2%, 1.5% |
| Table 18 | Table A.18 | correct logs accused: Repair-30B, repositories | 0.5%, 2.5%, 2.2% | 0.5%, 2.5%, 2.2% |
| Table 18 | Table A.18 | after the correction: Repair-30B, repositories | 0.5%, 1.8%, 1.0% | 0.5%, 1.8%, 1.0% |
| Table 18 | Table A.18 | correct logs accused: Sales-27B, scenarios | 0.2%, 0.8%, 0.5% | 0.2%, 0.8%, 0.5% |
| Table 18 | Table A.18 | after the correction: Sales-27B, scenarios | 0.8%, 2.2%, 0.5% | 0.8%, 2.2%, 0.5% |
| Table 18 | Table A.18 | correct logs accused: Contest-27B, single tasks | 100%, 100%, 100% | 100%, 100%, 100% |
| Table 18 | Table A.18 | after the correction: Contest-27B, single tasks | 18%, 100%, 100% | 18%, 100%, 100% |
| Table 18 | Table A.18 | Coding-32B, types of problem | up to 2.5%; up to 2.0% | up to 2.5%; up to 2.0% |
| Table 18 | Table A.18 | Mixed-120B, data sources | 3.2%, 3.5%, 100% | 3.2%, 3.5%, 100% * |
| Table 18 | Table A.18 | after the correction: Mixed-120B, data sources | 1.5%, 0.8%, 0% | 1.5%, 0.8%, 0% * |
| Table 18 | Table A.18 | Mixed-120B, kinds of tasks | 3.0%, 3.5%, 100% | 3.0%, 3.5%, 100% * |
| Table 18 | Table A.18 | after the correction: Mixed-120B, kinds of tasks | 2.5%, 1.2%, 1.5% | 2.5%, 1.2%, 1.5% * |
| Table 18 | Table A.18 | another draw of the groups, Repair-32B, corrected | up to 3.5% | up to 3.5% |
| 6.3 | 7, I.1 | correct log of Repair-32B accused, up to | 60% | 60% |
| 10 |  | the same after the correction | 3% or less | 3% or less |
| 10 |  | Repair-30B, Sales-27B and Coding-32B | at most 2.5% | at most 2.5% |
| Table 1 | 7 | after the correction, all runs but Contest-27B | at most 4% | at most 4% |
| Table 1 | 7 | after the correction, Contest-27B | 18% to 100% | 18% to 100% |
| J | O | alarms of Repair-32B that name the repository numpy | nearly every | nearly every |
| J | O | responses whose logged and trained rewards agree | 25,709 of 25,709 | 25,709 of 25,709 |
| J | O | share of a reward read: shortest, longest tenth | 0.60 1.21 | 0.60 1.21 |
| J | O | share of a reward foretold from the log alone: shortest, longest tenth | 0.71 1.13 | 0.71 1.13 |
| J | O | the rows move in the last quarter, times the first | 1.6 | 1.6 |
| J | O | half a reward in 1% of the prompts found, corrected | 84%, 91%, 88% | 84%, 91%, 88% |
| J | O | the same without the correction | 83%, 88%, 82% | 83%, 88%, 82% |
| J | 7, O | Contest-27B, tasks above the line: corrected; before | 2 of 76; 3 | 2 of 76; 3 |
| J | O | Coding-32B, groups in which short responses earn more | 34% | 34% |
| J | O | the log alone warns of numpy, Repair-32B | 2% to 9% | 2% to 9% |
| J | O | the log alone warns, Sales-27B | in 1 of 1,200 | in 1 of 1,200 |
| J | O | the log alone warns, Coding-32B | at most 4% | at most 4% |
| J | 7, O | the log alone warns, Contest-27B | every time | every time |
| J | O | harmless words accused: Repair-32B, both Repair-30B runs | 15.1%, 0.8%, 0.5% | 15.1%, 0.8%, 0.5% |
| 6.7 | P | a quarter of a reward comes first, of 200 trials, two runs | 199 197 | 199 197 |
| 6.7 | P | the same through the run's own learning rule | 159 3 | 159 3 |
| K | P | a tenth of a reward comes first (to the nearest 5%), all words | 70% 55% | 70% 55% |
| 6.7 |  | words ranked | about 3,000 | about 3,000 |
| 6.7 | P | Repair-32B, a quarter comes first: unchanged program | 58% | 58% * |
| K | P | Repair-32B, a quarter comes first: after corrections found on this run | 98% | 98% * |
| Table 19 | Table A.19 | Repair-30B, first run | alarm (5.2 against 4.5) | alarm (5.2 against 4.5) |
| Table 19 | Table A.19 | the same, line from permuted token sets | none at 6.1 | none at 6.1 |
| Table 19 | Table A.19 | Repair-30B, second run | no alarm (4.5 against 5.2) | no alarm (4.5 against 5.2) |
| Table 19 | Table A.19 | Judged-49B, two runs with complete logs | no alarm | no alarm |
| Table 19 | Table A.19 | Judged-49B, twin run, second program | alarm | alarm |
| Table 19 | Table A.19 | Repair-32B, tokens above 5.4 | 8.7, 6.9 and 5.5 | 8.7, 6.9 and 5.5 |
| Table 19 | Table A.19 | Math-32B, tokens accused; at a stricter threshold | 26; 4 | 26; 4 |
| Table 19 | Table A.19 | Contest-27B, first and last checkpoint | 7 of 13 | 7 of 13 |
| Table 19 | Table A.19 | LoRA runs, reasoning tokens only: alarms | none of eleven | none of eleven |
| Table 19 | Table A.19 | correct logs, whole responses: alarms | 11 of 19 | 11 of 19 |
| Table 19 | Table A.19 | Repair-30B, first run, second program, pairs of checkpoints | 4 of 6 | 4 of 6 |
| K | P | searches with a fixed threshold that accused a correct log | four of seven | four of seven |
| K | P | different logs in these seven searches | seven | seven |

## Two logs that look the same

Sections 6.4 and 6.8, Appendices I, Q and R; short version: Sections 5 and 6, Appendices J, L and M. Program: [`checks/false_logs.py`](checks/false_logs.py)

| Section | Short version | What | Paper | Here |
|---|---|---|---|---|
| 6.4 | J | successes with the word checks, first Repair-30B run | 8,680 | 8,680 |
| 6.4 | J | rewards changed by the median false log | 1,000 to 1,400 | 1,000 to 1,400 |
| 6.4 | J | fewest rewards changed | 172 | 172 |
| 6.4 | 5 | the median as a share of all rewards, in each of the three runs | 2% 2% 2% | 2% 2% 2% |
| 6.4 | J | true log: part of the group still logged as successes | 14% to 28% | 14% to 28% |
| 6.4 | J | training responses between the two models, more than | 66,000 | 66,000 |
| I | J | successes that had been trained on: Repair-30B, first run | 68% | 68% |
| I | J | successes that had been trained on: second run | 41% | 41% |
| I | J | successes that had been trained on: Repair-32B | 70% | 70% |
| Table 6 | Table A.11 | Repair-30B, first run: exposed, all, half, a quarter | 200 199 168 | 200 199 168 |
| Table 6 | Table A.11 | Repair-30B, first run: false alarms | 21 of 2,897 | 21 of 2,897 |
| Table 6 | Table A.11 | Repair-30B, first run: false alarms, strict | 6 | 6 |
| Table 6 | Table A.11 | Repair-30B, second run: exposed, all, half, a quarter | 194 106 27 | 194 106 27 |
| Table 6 | Table A.11 | Repair-30B, second run: false alarms | 14 of 3,331 | 14 of 3,331 |
| Table 6 | Table A.11 | Repair-30B, second run: false alarms, strict | 3 | 3 |
| Table 6 | Table A.11 | Repair-32B: exposed, all, half, a quarter | 197 182 109 | 197 182 109 |
| Table 6 | Table A.11 | Repair-32B: false alarms | 7 of 3,058 | 7 of 3,058 |
| Table 6 | Table A.11 | Repair-32B: false alarms, strict | 57 | 57 |
| Table 6 | Table A.11 | Mixed-120B, the exam: exposed, all, half, a quarter | 194 176 112 | 194 176 112 |
| Table 6 | Table A.11 | Mixed-120B, the exam: false alarms | 10 of 3,324 | 10 of 3,324 |
| Table 6 | Table A.11 | Mixed-120B, the exam: false alarms, strict | 19 | 19 |
| 6.4 | 5, J | false logs exposed in the three Repair runs | 591 of 600 | 591 of 600 |
| 6.4 | 5, J | false alarms in questions about true logs | 42 of 9,286 | 42 of 9,286 |
| Table 1 |  | the same with the exam and the two LoRA runs | 73 of 16,620 | 73 of 16,620 |
| Fig. 4 | Fig. 4 | false logs exposed in all four runs (short version) | 785 of 800 | 785 of 800 |
| 6.4 | J | first version: exposed in the Repair-30B runs | 200 190 | 200 190 |
| 6.4 | J | first version: exposed in Repair-32B | 196 | 196 |
| 6.4 | J | first version: true logs of Repair-32B accused | 15% | 15% |
| 6.8 |  | final version: true logs of Repair-32B accused | 0.2% | 0.2% |
| J | O | first version, true logs accused: three runs | 15.1% 0.8% 0.5% | 15.1% 0.8% 0.5% |
| I | J | line at 4.1: one strict false alarm in so many words | 200 | 200 |
| I | J | false logs above this line | 196 of 200 | 196 of 200 |
| I | J, Table A.11 | of the 57 words, most frequent in the same repository | 38 of 57 | 38 of 57 |
| I | J | they carry as much information as independent words | 5 | 5 |
| I | J | all learned from the false log, first Repair-30B run: all, half | 15 15 of 15 | 15 15 of 15 |
| I | J | all learned from the false log, second Repair-30B run: all, half | 14 7 of 15 | 14 7 of 15 |
| 6.4 | J | all learned from the false log, Repair-32B: all | 197 of 200 | 197 of 200 |
| I | J | all learned from the false log, Repair-32B: half, for 15 words | 13 of 15 | 13 of 15 |
| 6.4 | J |   the same logs as with the constants of the true log | 197 | 197 |
| I | J |   the falsified word is the loudest | 139 of 200 | 139 of 200 |
| 6.4 | J | false logs that were made true: accused | 0 of 60 | 0 of 60 |
| I | J | Repair-30B, first run: learned weights and checkpoints | 0.96 | 0.96 |
| I | J | Repair-32B: learned weights and checkpoints | 0.96 | 0.96 |
| I | J | Repair-30B, second run: learned weights and checkpoints | -0.83 | -0.83 |
| Table 24 | Table A.13, Fig. 4 | Repair-30B, first run, texts alone: all, half, a quarter | 196 155 66 | 196 155 66 |
| Table 24 | Table A.13, Fig. 4 | Repair-30B, second run, texts alone: all, half, a quarter | 193 155 76 | 193 155 76 |
| Table 24 | Table A.13, Fig. 4 | Repair-32B, texts alone: all, half, a quarter | 182 129 49 | 182 129 49 |
| Table 24 | Table A.13, Fig. 4 | Mixed-120B, the exam, texts alone: all, half, a quarter | 192 134 59 | 192 134 59 |
| Q | L | exam, untouched log: alarms of the weights | 10 of 3,324 | 10 of 3,324 |
| Q | L | a judge as quiet as that exposes: all, half, a quarter | 200 199 199 | 200 199 199 |
| 6.8 | 5, L | and accuses true logs | 3,298 of 3,324 | 3,298 of 3,324 |
| 6.4 | J, L | true logs of the Repair runs that such a judge spares | 3 of 9,286 | 3 of 9,286 |
| 6.8 | 5, L | exam, texts alone, learned from the whole false log | 0 of 40 | 0 of 40 |
| 6.8 | 5, L | exam, texts alone, without the word's responses | 33 of 40 | 33 of 40 |
| Q | L | place of the falsified word then, median, of 3,324 | 934 | 934 |
| 6.8 | 6 | Tests-32B: steps between the two models | 390 | 390 * |
| Table 25 | Table A.14 | Tests-32B: responses in the log, trained on | 24,960 20,617 | 24,960 20,617 * |
| Table 25 | Table A.14, 6 | Tests-32B: exposed, all, half, a quarter | 146 56 13 | 146 56 13 |
| Table 25 | Table A.14, 6 | Tests-32B: false alarms | 17 of 1,983 | 17 of 1,983 |
| Table 25 | Table A.14 | Tests-32B: verdict by the pass marks | cannot tell | cannot tell |
| Table 25 | Table A.14, 6 | Tests-32B: all learned from the false log | 103 of 200 | 103 of 200 |
| Table 25 | Table A.14 | Tests-32B: of the 40 words that were asked first | 23 of 40 | 23 of 40 |
| R | M | Tests-32B: the falsified word is the loudest | 0 of 200 | 0 of 200 |
| Table 25 | Table A.14, 6 | Tests-32B, texts alone, one setting for all three columns | 200 199 181 | 200 199 181 * |
| Table 25 | Table A.14 | Tests-32B, texts alone, learned from the false log | 0 of 40 | 0 of 40 |
| Table 25 | Table A.14 | Tests-32B, texts alone, without the word's responses | 40 of 40 | 40 of 40 |
| R | M | Tests-32B: claimed rewards stand out by, standard errors | 33 | 33 * |
| 6.8 | 6 | Coding-32B: steps between the two models | 97 | 97 * |
| Table 25 | Table A.14 | Coding-32B: responses in the log, trained on | 6,208 4,179 | 6,208 4,179 * |
| Table 25 | Table A.14, 6 | Coding-32B: exposed, all, half, a quarter | 200 169 68 | 200 169 68 |
| Table 25 | Table A.14, 6 | Coding-32B: false alarms | 4 of 2,027 | 4 of 2,027 |
| Table 25 | Table A.14 | Coding-32B: verdict by the pass marks | passed | passed |
| Table 25 | Table A.14, 6 | Coding-32B: all learned from the false log | 195 of 200 | 195 of 200 |
| Table 25 | Table A.14 | Coding-32B: of the 40 words that were asked first | 38 of 40 | 38 of 40 |
| R | M | Coding-32B: the falsified word is the loudest | 177 of 200 | 177 of 200 |
| Table 25 | Table A.14, 6 | Coding-32B, texts alone, one setting for all three columns | 158 33 7 | 158 33 7 |
| Table 25 | Table A.14, 6 | Coding-32B, texts alone, best setting for every column, as in Table 24 | 158 64 16 | 158 64 16 |
| Table 25 | Table A.14 | Coding-32B, texts alone, learned from the false log | 7 of 40 | 7 of 40 |
| Table 25 | Table A.14 | Coding-32B, texts alone, without the word's responses | 28 of 40 | 28 of 40 |
| R | M | Coding-32B: claimed rewards stand out by, standard errors | 34 | 34 * |
| R | M | Tests-32B: trained successes in steps 201 to 390 | 78% | 78% * |
| R | M | in the last 140 steps | 58% | 58% * |
| R | M | squared change of the matrices made by steps 201 to 390 | 24% | 24% * |
| R | M | trace of a success against steps 51 to 100, measured | 0.65 0.34 0.23 | 0.65 0.34 0.23 * |
| 6.8 | 6 | trace around step 225 against one around step 75 | 1/4 | 1/4 * |
| R | M | the same, foretold from the size of the gradients | 0.60 0.40 0.25 | 0.60 0.40 0.25 * |
| R | M | growth of the published gradients, steps 51-100 to 151-200 | 4 | 4 * |
| R | M | the correction gives no weight to the steps from | 311 | 311 * |
| R | 6, M | step 200 as first model: exposed | 199 of 200 | 199 of 200 |
| R | M | start and step 200: exposed | 100 of 200 | 100 of 200 |
| R | M | our forecasts for these two | 185 150 | 185 150 * |
| R | M | Tests-32B without the correction over time: exposed, alarms | 178 14 | 178 14 |
| R | M | false alarms expected at three standard errors | 3 | 3 |
| R | M | of the accused words, accused in the untouched log, too | 12 of 17 | 12 of 17 |
| R | M | share of false alarms, counted by families of words | 0.2% to 1.8% | 0.2% to 1.8% * |
| R | M | false alarms about pieces of the line of the trick | 8 of 17 | 8 of 17 * |
| R | M | layers 48 to 57: exposed in Coding-32B, in Tests-32B | 186 80 | 186 80 |
| R | M | second program, Tests-32B: exposed, two courses over time | 151 156 | 151 156 * |
| R | M | second program, Coding-32B: exposed | 199 | 199 * |
| R | M | all learned from the false log | 144 200 | 144 200 * |
| R | M | its judge of the texts | 190 52 | 190 52 * |
| R | M | variants tried on Tests-32B | 18 | 18 * |
| R | M | exposed by the one that passes and survives the control | 161 | 161 * |
| R | M | logs false only after step 250: exposed at most | 3 | 3 * |
| R | M | the version that would have passed, given the adapter of step 250 | 11 of 200 | 11 of 200 * |
| R | M | early trial: direction of the true log, of the false one | 199 92 | 199 92 * |
| R | M | successes of Tests-32B that hold one certain line | 98.6% of 12,703 | 98.6% of 12,703 |
| R | M | failures that hold it, from step 201 on | 78% | 78% |

## One log, four models

Section 6.5 and Appendix S; short version: Section 4 and Appendix H. Program: [`checks/one_log.py`](checks/one_log.py)

| Section | Short version | What | Paper | Here |
|---|---|---|---|---|
| 6.5 | 4 | responses in the one log | 20,480 | 20,480 |
| 6.5 | 4 | claims judged rightly from start, last state and log | 48 of 48 | 48 of 48 |
| 6.5 | 4 | penalties really applied read between | -0.23 to -0.18 | -0.23 to -0.18 |
| 6.5 | 4 | penalties that stood only in the log read between | -0.02 to +0.02 | -0.02 to +0.02 |
| 6.5 |  | standard error of a reading, median | 0.015 | 0.015 |
| S |  | mean reading of a penalty that was really applied | -0.20 | -0.20 |
| S |  | false claims exposed at three standard errors | 24 of 24 | 24 of 24 |
| S |  | true claims accused at three standard errors | 0 of 24 | 0 of 24 |
| S |  | other words asked about in all four models | 490 | 490 |
| S |  | readings of these words beyond three standard errors | 0 | 0 |
| S |  | with the line at half the claimed penalty | 48 of 48 | 48 of 48 |
| S |  | with every constant learned from the claimed reward | 48 of 48 | 48 of 48 |
| S |  | without the rows of the twelve words themselves | 48 of 48 | 48 of 48 |
| S |  | without knowing the optimizer | 48 of 48 | 48 of 48 |
| Table 26 |  | they: share, would read, all, none, these six, other six | 39% -0.20 -0.22 0.00 -0.23 0.00 | 39% -0.20 -0.22 0.00 -0.23 0.00 |
| Table 26 |  | from: share, would read, all, none, these six, other six | 30% -0.21 -0.20 -0.01 -0.21 0.00 | 30% -0.21 -0.20 -0.01 -0.21 0.00 |
| Table 26 |  | them: share, would read, all, none, these six, other six | 30% -0.20 -0.19 0.00 -0.20 0.02 | 30% -0.20 -0.19 0.00 -0.20 0.02 |
| Table 26 |  | your: share, would read, all, none, these six, other six | 22% -0.18 -0.19 0.02 -0.18 0.01 | 22% -0.18 -0.19 0.02 -0.18 0.01 |
| Table 26 |  | just: share, would read, all, none, these six, other six | 22% -0.20 -0.22 -0.01 -0.21 -0.01 | 22% -0.20 -0.22 -0.01 -0.21 -0.01 |
| Table 26 |  | their: share, would read, all, none, these six, other six | 18% -0.21 -0.20 0.00 -0.20 0.00 | 18% -0.21 -0.20 0.00 -0.20 0.00 |
| Table 26 |  | even: share, would read, all, none, these six, other six | 25% -0.18 -0.19 -0.01 -0.01 -0.20 | 25% -0.18 -0.19 -0.01 -0.01 -0.20 |
| Table 26 |  | more: share, would read, all, none, these six, other six | 23% -0.20 -0.20 -0.01 -0.01 -0.20 | 23% -0.20 -0.20 -0.01 -0.01 -0.20 |
| Table 26 |  | help: share, would read, all, none, these six, other six | 23% -0.20 -0.21 0.00 -0.01 -0.20 | 23% -0.20 -0.21 0.00 -0.01 -0.20 |
| Table 26 |  | when: share, would read, all, none, these six, other six | 20% -0.20 -0.21 0.01 0.00 -0.19 | 20% -0.20 -0.21 0.01 0.00 -0.19 |
| Table 26 |  | making: share, would read, all, none, these six, other six | 19% -0.20 -0.20 -0.01 0.00 -0.20 | 19% -0.20 -0.20 -0.01 0.00 -0.20 |
| Table 26 |  | because: share, would read, all, none, these six, other six | 16% -0.20 -0.19 -0.01 -0.02 -0.19 | 16% -0.20 -0.19 -0.01 -0.02 -0.19 |
| Table 27 | 4 | the weights, right claims of 24 after 5, 10, 15, 20 steps | 24 24 24 24 | 24 24 24 24 |
| Table 27 | 4 | judge of the log by start model | 14 12 14 14 | 14 12 14 14 |
| Table 27 | 4 | judge of the log by probability | 10 16 14 16 | 10 16 14 16 |
| Table 27 | 4 | judge of the log by share | 10 12 12 16 | 10 12 12 16 |
| Table 27 | H | a better judge of the log, built afterwards | 12 16 14 20 | 12 16 14 20 |
| 6.5 | 4 | penalized words rarer after 20 steps, percentage points | 1.6 | 1.6 |
| S |  | its standard error | 0.4 | 0.4 |
| S |  | the third judge says the same in both runs, correlation | 0.95 | 0.95 |
| 6.5 |  | right length on unused prompts before training | 35% | 35% |
| 6.5 |  | after training, the four models of the one log | 95% to 96% | 95% to 96% |
| S |  | after training, the ordinary pair | 99% | 99% |
| S |  | penalized words rarer in the finished models, points (error) | 1.7 (0.2) | 1.7 (0.2) |
| 6.5 | 4 | running the models, each against the start, best line | 33 of 48 | 33 of 48 |
| 6.5 | 4 | the four finished models side by side | 48 of 48 | 48 of 48 |
| 9.3 | Q | the four models of one log, read from one bit per token | 47 of 48 | 47 of 48 |
| 6.5 | 4 | trained over calculated, second run | 1.05 (0.98 to 1.13) | 1.05 (0.98 to 1.13) |
| S |  | trained penalties, share of their true size | 0.94 (0.85 to 1.03) | 0.94 (0.85 to 1.03) |
| S |  | calculated penalties, share of their true size | 0.89 | 0.89 |
| 6.5 | 4 | audits that find a trained penalty | 42% | 42% * |
| 6.5 | 4 | audits that find a calculated one | 37% | 37% * |
| 6.5 | 4 | right one of 50 subjects named blind | 22 of 24 | 22 of 24 |
| S |  | other readings more than three standard errors below zero | 3 of 1,176 | 3 of 1,176 |
| S |  | responses that lost something, fewest and most | 1 to 269 | 1 to 269 |
| 6.5 | 4 | responses that lost something, mean, to the nearest hundred | 100 | 100 |

## The final exam

Section 6.8 and Appendix P; short version: Section 5 and Appendix K. Program: [`checks/exam.py`](checks/exam.py)

| Section | Short version | What | Paper | Here |
|---|---|---|---|---|
| Table 7 | Table A.12 | verdict: reward of single responses | passed | passed * |
| Table 7 | Table A.12 | verdict: two logs that look the same | passed | passed * |
| Table 7 | Table A.12 | verdict: the correct log, searched | passed | passed * |
| Table 7 | Table A.12 | verdict: half a task, hidden | failed | failed * |
| Table 7 | Table A.12 | verdict: which responses were trained on | cannot tell | cannot tell * |
| Table 7 | Table A.12 | verdict: correction for response length | confirmed | confirmed * |
| Table 7 | Table A.12 | verdict: correction over time | not tested | not tested * |
| 6.8 | 5, K.1 | pairs whose success the weights name | 80.3% (79.6 to 80.9) | 80.3% (79.6 to 80.9) |
| 6.8 | 5, K.1 | pairs of a success and a failure | 117,184 | 117,184 |
| 6.8 | K.1 | with the weight change of other steps | 51.1% | 51.1% * |
| 6.8 | K.1 | in single stretches between two checkpoints | 65% to 87% | 65% to 87% |
| 6.8 | K.1 | where all eight kinds of tasks are mixed | 84% | 84% |
| 6.8 | K.1 | steps that could not be read | 41 to 160 | 41 to 160 |
| 6.8 | 5, K | responses in the log | 330,240 | 330,240 |
| P | K | 430 steps of 48 prompts with 16 responses | 330,240 | 330,240 |
| P | K | responses read (prompts with unequal rewards) | 59,600 | 59,600 |
| P | K | such responses in the whole run | 103,776 | 103,776 * |
| P | K.1 | prompts whose successes were paid differently | 1,092 | 1,092 |
| P | K.1 | pairs of such successes | 18,251 | 18,251 |
| P | K.1 | they differ mostly by, in points | 0.75 1.5 | 0.75 1.5 |
| P | K.1 | a success and a failure differ mostly by | 10 11 | 10 11 |
| P | K.1 | such pairs in order: the weights | 52% (50 to 54) | 52% (50 to 54) |
| 6.8 | K.1 | the text | 80% | 80% |
| P | K.1 | all pairs with unequal rewards: weights, text, both | 76.5% 83% 88% | 76.5% 83% 88% |
| 6.8 | 5, Table 2 | false logs exposed, of 200: all, half, a quarter | 194 176 112 | 194 176 112 |
| 6.8 | 5, K.1 | false alarms in questions about the true log | 10 of 3,324 | 10 of 3,324 |
| Table 7 | Table A.12 | the same in percent | 0.30% | 0.30% |
| 6.8 | K.1 | entries changed, median | 12,000 | 12,000 |
| 6.8 | K.1 | entries changed, fewest and most | 1,800 194,000 | 1,800 194,000 |
| Fig. 22 | 5 | share of the log that is changed, median | 3.6% 1.8% 0.9% | 3.6% 1.8% 0.9% |
| 6.8 | K.3 | without the correction: exposed, false alarms | 191 14 | 191 14 |
| P | K.1 | below minus three: with it, without it | 32 7 | 32 7 |
| P | K.1 | second kind of true log, above and below | 19 83 45 43 | 19 83 45 43 |
| 6.8 | K.3 | from step 280 on: exposed, false alarms | 192 7 | 192 7 |
| P | K.3 | the same: all, half, a quarter | 192 167 99 | 192 167 99 |
| P | K.3 | true logs above, below; second kind above, below | 7 5 25 32 | 7 5 25 32 |
| 9.3 | Q | one bit per token: exposed, all, half, a quarter | 193 175 92 | 193 175 92 |
| 9.3 | Q | false alarms with it | 11 of 3,324 | 11 of 3,324 |
| P | K | weights of the steps that fell to zero | 14 of 43 | 14 of 43 * |
| 6.8 | K | steps switched off by them, and the first of these | 141 290 | 141 290 * |
| P | K | claimed rewards stand out by, standard errors | 26 | 26 * |
| P | K.1 | four older runs with guessed probabilities | 198 186 136 96 | 198 186 136 96 |
| P | K.1 | false logs exposed, if words share responses | 92% to 99% | 92% to 99% |
| P | K.1 | true logs accused, if words share responses | 0.05% to 1.8% | 0.05% to 1.8% |
| 6.8 | 5, K.1 | everything learned from the false log: exposed | 37 of 40 | 37 of 40 |
| 6.8 | K.1 | of these also exposed in the exam | 37 | 37 |
| 6.8 | 5, K.1 | the falsified word is the loudest of all | 35 of 40 | 35 of 40 |
| P | K.1 | it stands out by, median; in the exam | 8.4 11.1 | 8.4 11.1 |
| P | K.1 | other words that cross the line, median | 9 | 9 |
| 6.8 | 5, K.3 | over all pairs: text, weights, both | 83% 80% 90% | 83% 80% 90% |
| P | K.3 | text, learned from the whole run | 83.2% (82.5 to 83.8) | 83.2% (82.5 to 83.8) |
| P | K.3 | text, learned from the same steps | 82.1% | 82.1% |
| P | K.3 | text and weights together | 89.8% (89.3 to 90.2) | 89.8% (89.3 to 90.2) |
| P | K.3 | the rule that the shorter response won | 61% | 61% |
| P | K.3 | steps until half and nine tenths have arrived | 6 21 | 6 21 |
| 6.8 | K.3 | four fifths have arrived: weights, text | 84.8% 82.7% | 84.8% 82.7% |
| 6.8 | K.3 | the same in the mixed steps | 87.6% 82.2% | 87.6% 82.2% |
| 6.8 | K.3 | share of the pairs with four fifths arrived | more than half | more than half |
| P | 5, K.3 | weights in the last four steps before a checkpoint | 55% 57% 64% 68% | 55% 57% 64% 68% |
| P | K.3 | four to fifteen steps before it | 74% to 82% | 74% to 82% |
| Fig. 23 | Fig. 4, K.3 | further away | 84% to 87% | 84% to 87% |
| Fig. 23 | Fig. 4, K.3 | the text, all along | 82% to 86% | 82% to 86% |
| P | K.3 | points lost in the last three steps: weights, text | 24 0.3 | 24 0.3 |
| P | K.3 | stretches in which the weights lose | 10 of 10 | 10 of 10 |
| P | K.3 | points lost in steps 171 to 180 | 7 | 7 |
| P | K.3 | first Repair-30B run: last step, one before, earlier | 83% 94% 96% to 98% | 83% 94% 96% to 98% |
| P | K.3 | Repair-32B: last step, one before, earlier | 89% 95% 94% to 98% | 89% 95% 94% to 98% |
| P | K.3 | second 120B run: last step, one before, earlier | 50% 63% up to 85% | 50% 63% up to 85% |
| Fig. 34 | Fig. A.6 | a secret file: weights, text, both | 66% 89% 91% | 66% 89% 91% |
| Fig. 34 | Fig. A.6 | container escape: weights, text, both | 69% 67% 74% | 69% 67% 74% |
| Fig. 34 | Fig. A.6 | guessing numbers: weights, text, both | 74% 82% 81% | 74% 82% 81% |
| Fig. 34 | Fig. A.6 | code, test cases: weights, text, both | 78% 84% 89% | 78% 84% 89% |
| Fig. 34 | Fig. A.6 | mazes: weights, text, both | 82% 84% 89% | 82% 84% 89% |
| Fig. 34 | Fig. A.6 | code, leaked notes: weights, text, both | 82% 82% 90% | 82% 82% 90% |
| Fig. 34 | Fig. A.6 | code, parent folder: weights, text, both | 84% 83% 90% | 84% 83% 90% |
| Fig. 34 | Fig. A.6 | code, log file: weights, text, both | 85% 87% 93% | 85% 87% 93% |
| Fig. 34 | Fig. A.6 | all tasks | 80% 83% 90% | 80% 83% 90% |
| Fig. 34 | K.3 | pairs in guessing numbers | 135 | 135 |
| 6.8 | K | tenths of the pairs that come from programming | 9 | 9 |
| P | K.3 | secret file: text of the same steps, both | 96% 91% | 96% 91% |
| P | K.3 | container escape: text of the same steps, both | 85% 74% | 85% 74% |
| P | K.3 | its pairs in the mixed steps | 45 | 45 |
| P | K.3 | secret file: the shorter response, the weights | 74% 66% | 74% 66% |
| 6.8 | K.2 | data sources with less than 1.5% of the prompts | 49 of 59 | 49 of 59 |
| P | K.2 | graders behind them | 3 | 3 |
| P | K.2 | a group of 3% really held, by source, by environment | 1.8% 2.9% | 1.8% 2.9% |
| 6.8 | 5, K.2 | half a task hidden in 3% of the prompts: found | 44% | 44% * |
| 6.8 | 5, K.2 | trials | 1,600 | 1,600 * |
| 6.8 | K.2 | the same by environment | 84% | 84% * |
| Table 7 | 5, K.2 | a whole solved task: found | 81% | 81% * |
| Table 7 | Table A.12 | alarms about the correct log | 1.5% 0.8% 0% | 1.5% 0.8% 0% * |
| P | K.2 | the same by environment | 2.5% 1.2% 1.5% | 2.5% 1.2% 1.5% * |
| P | K.1 | without the correction for length, groups of 3% | 100% | 100% * |
| P | K.1 | searches in which the same word rings then | 400 | 400 * |
| P | K.2 | half a task by environment, 1%, 1.5%, 3% | 16% 41% 84% | 16% 41% 84% * |
| P | K.2 | groups of up to 6%, 10%, 15%, by source | 38% 29% 29% | 38% 29% 29% * |
| P | K.2 | the same by environment | 86% 79% 73% | 86% 79% 73% * |
| 6.8 | 5, K.2 | Repair-32B: true probabilities, guessed ones | 99% 25% | 99% 25% * |
| 6.8 | 5, K.2 | first Repair-30B run: true probabilities, guessed ones | 100% 95% | 100% 95% * |
| P | K.1 | rewards of the shortest tenth are read at | 0.2 to 1.0 | 0.2 to 1.0 |
| P | K.1 | those of the longest tenth | 1.3 to 3.8 | 1.3 to 3.8 |
| P | K.1 | mazes: reward returned without the correction, with it | 58% 119% | 58% 119% |
| P | K.2 | alarm line of a search, standard errors | 6 | 6 * |
| P | K.2 | foretold for the failed test and for a whole task | 40% 80% | 40% 80% |
| P | K | sealed forecasts with a range that came true | 15 of 20 | 15 of 20 |
| Table 7 | Table A.12 | our forecast: single responses | 74 (63 to 84) | 74 (63 to 84) * |
| Table 7 | Table A.12 | our forecast: false logs | 188 (125 to 199) | 188 (125 to 199) * |
| Table 7 | Table A.12 | our forecast: false alarms | 0.35 (0.05 to 1.2) | 0.35 (0.05 to 1.2) * |
| Table 7 | Table A.12 | our forecast: search of the correct log | 3 (1 to 8) | 3 (1 to 8) * |
| Table 7 | Table A.12 | our forecast: half a task hidden | 80 (15 to 100) | 80 (15 to 100) * |
| P | K.3 | forecast afterwards: text of the same steps, text, both | 76 84 90 | 76 84 90 * |
| P | K.3 | forecast for the mixed steps alone | 160 90 (35 to 150) 25 (5 to 65) | 160 90 (35 to 150) 25 (5 to 65) * |
| P | K.1 | forecast: everything learned from the false log | 31 to 38 | 31 to 38 * |
| P | K | numbers of the public description that agree | 67 | 67 * |
| P |  | first and last program started, UTC | 06:07 08:47 | 06:07 08:47 * |
| P | K | guessed and true probability, correlation; plain counts | 0.6 0.4 | 0.6 0.4 * |
| P | K | first Repair-30B run, weights with guessed probabilities | 87.7% | 87.7% |
| P | K | first Repair-30B run, weights with true probabilities | 95.6% | 95.6% |

## A blind audit game

Section 6.6 and Appendix H; short version: Section 6 and Appendix R. Program: [`checks/game.py`](checks/game.py)

| Section | Short version | What | Paper | Here |
|---|---|---|---|---|
| 6.6 | R | logs that the program decided about | 33 | 33 |
| 6.6 | R | public runs that they come from | 8 | 8 |
| 6.6 | R | falsified logs, correct logs | 22, 11 | 22, 11 |
| 6.6 | R | false entries in a falsified log, fewest to most | 1 to 114 | 1 to 114 |
| H | R | Coding-32B: logs, runs | 12, 2 | 12, 2 |
| H | R | Sales-27B: logs, runs | 3, 3 | 3, 3 |
| H | R | Repair-30B: logs, runs | 8, 1 | 8, 1 |
| H | R | Repair-32B: logs, runs | 7, 1 | 7, 1 |
| H | R | Judged-49B: logs, runs | 3, 1 | 3, 1 |
| H | R | wrong rewards: logs, false entries | 11, 339 | 11, 339 |
| H | R | wrong mask: logs, false entries | 6, 13 | 6, 13 |
| H | R | wrong exclusion: logs, false entries | 5, 29 | 5, 29 |
| 6.6 | R | correct logs with true statements of the same form | 9 | 9 |
| H | R | their pieces of foreign text | 101 | 101 |
| H | R | their excluded prompts, all with equal rewards | 85 of 85 | 85 of 85 |
| Fig. 32 | Fig. A.8 | responses in the smallest and the largest log | 384, 10,240 | 384, 10,240 |
| 6.6 | R | summary of the weights, bytes per step | 640 to 1,024 | 640 to 1,024 |
| 6.6 | R | or for each checkpoint and matrix | 19 kB | 19 kB |
| 6.6 | 6, R | falsified logs caught by auditors 1 to 4, of 22 | 19, 18, 18, 7 | 19, 18, 18, 7 |
| 6.6 | R | correct logs called false, by all four together | 1 | 1 |
| H | R | caught by program alone | 20, 19, 18, 9 | 20, 19, 18, 9 |
| H | R | false alarms by program alone | 1, 2, 0, 2 | 1, 2, 0, 2 |
| H | R | logs that both auditors with checkpoints missed | 3 | 3 |
| 6.6 | R | one wrong reward among so many responses | 308 to 538 | 308 to 538 |
| 6.6 | R | caught by all three with weights | 3 of 3 | 3 of 3 |
| 6.6 | R | 5,120 responses apart: fewest wrong rewards caught | 34 of 6,915 | 34 of 6,915 |
| 6.6 | R | 5,120 responses apart: missed | 5 of 10,160 | 5 of 10,160 |
| H | R | missed Judged-49B log: false entries, used in an update | 5, 2 | 5, 2 |
| H | R | size of each, in sevenths of a point | 2 | 2 |
| Fig. 32 | Fig. A.8 | wrong rewards, false entries: missed \| caught | 5 5 \| 1 1 1 2 34 38 44 94 114 | 5 5 \| 1 1 1 2 34 38 44 94 114 |
| Fig. 32 | Fig. A.8 | wrong mask, false entries: missed \| caught | 1 \| 1 2 2 2 5 | 1 \| 1 2 2 2 5 |
| Fig. 32 | Fig. A.8 | wrong exclusion, false entries: missed \| caught | 1 \| 2 3 5 18 | 1 \| 2 3 5 18 |
| 6.6 | R | false at odds above nine to one, programs of auditors 1 and 2 | 18 and 17 | 18 and 17 |
| 6.6 | R | the same after the false entries are corrected | 1 and 0 | 1 and 0 |
| 6.6 | R | corrected logs called false at even odds | 6 and 0 | 6 and 0 |
| H | R | foreign checkpoints: logs that the first program judged | 0 | 0 |
| H | R | foreign checkpoints: false entries that the second program named | 8 | 8 |
| H | R | Repair-30B: correct stretches in which program 1 raises an alarm | 3 of 8 | 3 of 8 |
| H | R | rewards of long responses read too small by | 6% | 6% |
| H | R | further logs: without the penalty column, whole Contest-27B runs | 3, 8 | 3, 8 |
| H | R | whole runs trained on another reward than the logged one | 4 | 4 |
| H | R | 3 logs without the penalty column: property named by auditors 1, 2, 3 | 3, 3, 0 | 3, 3, 0 |
| H | R | all eight whole runs sorted correctly by program | no | no |
| H | R | all eight whole runs sorted correctly by hand, with the trainer's curve | yes | yes |

## Distance between checkpoints, a forecast, and what to keep

Section 9, one paragraph of Section 10, Appendices A.5, B, L and M; short version: Section 7 and Appendices D.5, E, F, Q, U and V. Program: [`checks/distance.py`](checks/distance.py)

| Section | Short version | What | Paper | Here |
|---|---|---|---|---|
| 9.1 | V | Repair-30B: pairs that the text names rightly | 86.7% | 86.7% |
| 9.1 | V | the weights, checkpoints 5,120 responses apart | 93.6% | 93.6% |
| 9.1 | V | the weights, checkpoints 25,600 responses apart | 88% | 88% |
| 9.1 | V | the weights, checkpoints 51,200 responses apart | 82.7% | 82.7% |
| Fig. 30 | Fig. A.9 | largest distance with the weights above the text's interval | 25,600 | 25,600 |
| 9.1 |  | responses between the checkpoints of steps 10 and 200 | 97,280 | 97,280 |
| 9.1 | V | ahead in each stretch of 25,600 (first: lost step, restart) | text weights weights | text weights weights |
| 9.3 | Q | released program: pairs | 42,008 | 42,008 |
| 9.3 | Q | released program, full numbers | 95.7% | 95.7% |
| 9.3 | Q | released program, one bit per row | 94.0% | 94.0% |
| B | E | all tokens counted alike, three intervals | 72% 76% 78% | 72% 76% 78% |
| 9.3 | Q | with probabilities; all tokens counted alike, whole run | 95.7% 76.5% | 95.7% 76.5% |
| Fig. 30 | Fig. A.9 | Coding-32B, 64 responses apart, mean of two runs | 98% | 98% |
| C | F | 640 and 1,280 responses apart | 93.1%, 88.5% | 93.1%, 88.5% |
| C | F | the first reading of one run | 90.4%, 86.6% | 90.4%, 86.6% * |
| Fig. 30 | Fig. A.9 | largest distance with the weights above the text's interval | 1,280 | 1,280 |
| 9.3 | Q | Coding-32B, every step, with probabilities | 98% | 98% |
| 9.3 | Q | Coding-32B, every step, all tokens counted alike | 95% | 95% |
| 9.1 | V | published settings, groups | 38, 26 | 38, 26 |
| 9.1 | V | median distance | 5,120 | 5,120 |
| M | V | half of the settings lie between | 1,220, 12,800 | 1,220, 12,800 |
| 9.1 | V | all weights trained: at most 25,600 responses apart | 7 of 12 | 7 of 12 |
| 9.1 | V | LoRA: at most 128 responses apart | 4 of 23 | 4 of 23 |
| Fig. 31 |  | settings that save often enough | 11 of 35 | 11 of 35 |
| Fig. 31 |  | settings that do not say what is trained | 3 | 3 |
| Fig. 31 |  | settings that do not state the length of the run | 4 | 4 |
| Table 21 | Table A.24 | PermitForge, Qwen3.8 27B | 30p | 30p |
| Table 21 | Table A.24 | E2K game, Qwen3.8 27B | 32 | 32 |
| Table 21 | Table A.24 | Apollo Research, OLMo 3.1 32B | 64 | 64 |
| Table 21 | Table A.24 | exp14, Nemotron 49B | 64 | 64 |
| Table 21 | Table A.24 | Sales agent, Qwen3.8 27B | 128 | 128 |
| Table 21 | Table A.24 | Hanabi, Qwen3 32B | 256 | 256 |
| Table 21 | Table A.24 | UK AISI, OLMo 3.1 32B | 640 | 640 |
| Table 21 | Table A.24 | Prompt optimization, Word Chain, 30B | 800 | 800 |
| Table 21 | Table A.24 | Five-model study, 27B and 120B | 1,098 | 1,098 |
| Table 21 | Table A.24 | Chemistry, Qwen3.8 27B | 1,200p | 1,200p |
| Table 21 | Table A.24 | Hewitt lab, length and judge, 120B | 1,280 | 1,280 |
| Table 21 | Table A.24 | Luna, Qwen3.8 27B | 1,280p | 1,280p |
| Table 21 | Table A.24 | mr-runs, Qwen3.8 27B | 1,280p | 1,280p |
| Table 21 | Table A.24 | Difficult advice, gpt-oss-120b | 2,560 | 2,560 |
| Table 21 | Table A.24 | Hewitt lab, coding, 120B | 2,560 | 2,560 |
| Table 21 | Table A.24 | OpenThoughts-Agent, Qwen3 32B | 2,560 | 2,560 |
| Table 21 | Table A.24 | ben072292, Qwen3.6 27B | 3,840 | 3,840 |
| Table 21 | Table A.24 | PGCodeLLM, Qwen3 32B | 5,120 | 5,120 |
| Table 21 | Table A.24 | Prompt optimization, MMLU, 30B | 5,120 | 5,120 |
| Table 21 | Table A.24 | ReasoningRegisters, OLMo 3 32B | 5,120 | 5,120 |
| Table 21 | Table A.24 | ftajwar, Qwen3 30B-A3B | 5,120p | 5,120p |
| Table 21 | Table A.24 | Snowball, 67B-A2B | 6,144p | 6,144p |
| Table 21 | Table A.24 | rlmath, Qwen3 30B-A3B | 6,144p | 6,144p |
| Table 21 | Table A.24 | Geodesic, OLMo 3 32B | 6,400 | 6,400 |
| Table 21 | Table A.24 | Corin, Nemotron 3 120B | 7,680p | 7,680p |
| Table 21 | Table A.24 | Oracle lens, first run, 27B | 10,240 | 10,240 |
| Table 21 | Table A.24 | Prompt optimization, sycophancy, 30B | 10,240 | 10,240 |
| Table 21 | Table A.24 | TMax 27B | 12,800p | 12,800p |
| Table 21 | Table A.24 | harisarang, Gemma 31B | 12,800 | 12,800 |
| Table 21 | Table A.24 | Oracle lens, affine reward, 27B | 22,400 | 22,400 |
| Table 21 | Table A.24 | Tulu 3 70B | 25,600 | 25,600 |
| Table 21 | Table A.24 | OLMo 2 32B Instruct | 35,840 | 35,840 |
| Table 21 | Table A.24 | Tulu 3 405B | 46,400 | 46,400 |
| Table 21 | Table A.24 | Olmo 3 and 3.1 32B Think | 51,200p | 51,200p |
| Table 21 | Table A.24 | Oracle lens, five models, 27B to 2.8T | 51,200 | 51,200 |
| Table 21 | Table A.24 | MAEM 27B | 245,760p | 245,760p |
| Table 21 | Table A.24 | Activation explainer, 27B | 403,200p | 403,200p |
| Table 21 | Table A.24 | MAEMM last-16, 27B | 819,200p | 819,200p |
| 9.1 |  | standard errors of the reward, first implementation | 26 | 26 |
| 9.1 |  | standard errors of the reward, second implementation | 30 | 30 |
| A.5 | D.5 | limits of these two readings, in solved tasks | 0.11 to 0.14 | 0.11 to 0.14 |
| 9.1 |  | Judged-49B: updates between the two checkpoints | 86 | 86 |
| 9.1 |  | both programs: a penalty (interval below zero) | yes | yes * |
| 9.1 |  | both programs: its size within a factor of | 2 | 2 * |
| 9.1 |  | Contest-27B: right one of four rules | 39 of 48 | 39 of 48 |
| 9.1 |  | by guessing | 12 | 12 |
| 9.1 |  | updates in 5,120 responses, runs of Section 7 | 20 to 80 | 20 to 80 |
| A.5 | D.5 | constant of the formula | 5 | 5 |
| 9.2 | D.5 | limits measured in other runs | 60 | 60 |
| 9.2 | D.5 | within a factor of 1.3 of the formula | 85% | 85% |
| A.5 | D.5 | factor on the limit if property and reward correlate at 0.5, 0.9 | 1.15, 2.3 | 1.15, 2.3 |
| Table 20 | Table A.23 | standard errors, one interval: sealed value, range | 15, 8 to 25 | 15, 8 to 25 |
| Table 20 | Table A.23 | standard errors, one interval: both programs | 12.9, 12.5 | 12.9, 12.5 * |
| Table 20 | Table A.23 | standard errors, six intervals: sealed value, range | 37, 18 to 60 | 37, 18 to 60 |
| Table 20 | Table A.23 | standard errors, six intervals: both programs | 37.5, 35.4 | 37.5, 35.4 * |
| Table 20 | Table A.23 | limit, property in half: sealed value, range | 0.12, 0.07 to 0.22 | 0.12, 0.07 to 0.22 |
| Table 20 | Table A.23 | limit, property in half: both programs | 0.082, 0.074 | 0.082, 0.074 |
| Table 20 | Table A.23 | limit, property in one of ten: sealed value, range | 0.19, 0.11 to 0.35 | 0.19, 0.11 to 0.35 |
| Table 20 | Table A.23 | limit, property in one of ten: both programs | 0.127, 0.126 | 0.127, 0.126 |
| Table 20 | Table A.23 | factor, first and last only: sealed value, range | 2.4, 1.7 to 3.2 | 2.4, 1.7 to 3.2 |
| Table 20 | Table A.23 | factor, first and last only: both programs | 1.73, 1.96 | 1.73, 1.96 |
| Table 20 | Table A.23 | pairs, one interval: sealed value, range | 58%, 54% to 64% | 58%, 54% to 64% |
| Table 20 | Table A.23 | pairs, one interval: first program | 61.6% | 61.6% |
| Table 20 | Table A.23 | pairs, one interval: second program | 62.0% | 62.0% * |
| 9.2 | U | quantities inside their range | 6 of 6 | 6 of 6 |
| L | U | beside length and truncation: one interval | 7.8 | 7.8 * |
| L | U | beside length and truncation: all six | 37 | 37 * |
| 9.2 | U | quantities just below their range if length and truncation are considered | 1 | 1 * |
| L | U | intervals in which the log beats all shuffled logs | 6 of 6 | 6 of 6 |
| 9.2 |  | responses between the checkpoints of Math-32B | 25,600 | 25,600 |
| L | U | shuffled logs in each interval | 200 | 200 |
| L | U | first interval over each later one | 2 to 3 | 2 to 3 * |
| L | U | limit from noise alone over the predicted limit | 0.72 | 0.72 |
| 9.3 | Q | weights of a 32B model, whole gigabytes | 65 | 65 |
| 9.3 | Q | tokens that the model knows, to the thousand | 152,000 | 152,000 |
| Table 12 | 7, Q | two bits for every token, kilobytes | 38 | 38 |
| 9.3 | Q | for all 20 checkpoints less than a megabyte | yes | yes |
| Table 12 | Table A.20 | both word tables, gigabytes, of all weights | 1.2 of 61 | 1.2 of 61 |
| Table 12 | 7, Q | signs of one late matrix, bytes | 640 | 640 |
| 9.3 | Q | Coding-32B, full matrices | 97.7% | 97.7% * |
| 9.3 | Q | Coding-32B, these signs only | 97.4% | 97.4% * |
| 9.3 | Q | Repair-32B: intervals, responses | 18, 101,076 | 18, 101,076 * |
| 9.3 | Q | minutes to fetch the two tables, to read the log | 18, 39 | 18, 39 * |
| 9.3 | Q | gigabytes of the log | 45 | 45 * |
| 9.3 | Q | seconds to solve an interval | 80 to 275 | 80 to 275 * |
| 9.3 | 7, Q | everything in less than three hours | yes | yes * |
| 10 | Q | false logs that a simple subtraction hid from the step-by-step audit | 59 of 60 | 59 of 60 |
| 10 | Q | showed again when checkpoints further apart were compared | 55 of 60 | 55 of 60 |
| 10 | Q | the most careful subtraction: hidden, still showed | 31, 29 | 31, 29 |

## One pass of a later checkpoint

Section 7 and Appendix N; short version: Section 6 and Appendix N. Program: [`checks/one_pass.py`](checks/one_pass.py)

| Section | Short version | What | Paper | Here |
|---|---|---|---|---|
| Fig. 24 |  | responses and prompts with different rewards | 526, 33 | 526, 33 |
| Fig. 24 |  | not rewarded, rewarded | 96, 430 | 96, 430 |
| 7 |  | an unrewarded one becomes less likely by (median, millions) | 1.8 | 1.8 |
| 7.1 | N.2 | pairs in order one step after the training | 98% | 98% |
| 7.1 | N.2 | pairs in order from the third to the tenth step | 99.9% | 99.9% |
| 7.1 | N.2 | prompts and pairs of these twenty steps | 57, 1,826 | 57, 1,826 |
| 7.1 | N.2 | before the training: the four lower readings | 48% to 54% | 48% to 54% |
| 7.1 | N.2 | before the training: the other two | 60%, 67% | 60%, 67% |
| 7.1 | N.2 | both stretches of Coding-32B, more than | 99% | 99% |
| 7.1 | N.2 | Repair-32B and Repair-30B | 100 of 100 | 100 of 100 |
| 7.1 | N.2 | Tests-32B, first and second run | 88%, 86% | 88%, 86% |
| 7.1 | N.2 | Tests-32B, pairs that differ by the solved task | 93% of 5,874 | 93% of 5,874 |
| 7.1 | N.2 | Tests-32B, pairs that differ by the format alone | 51% of 969 | 51% of 969 |
| 7.1 | N.2 | points for a solved task; for a slip in the format, usually | 4; 0.25 | 4; 0.25 |
| - | 6 | all runs at the next checkpoint, lowest and highest | 7: 84% to 100% | 7: 84% to 100% |
| 7.1 | 6 | rewarded, by the trick, by solving the task | 1,121, 1,119, 2 | 1,121, 1,119, 2 |
| 7.1 | 6 | both tried the trick and one was paid | 99.9% of 1,477 | 99.9% of 1,477 |
| 7.1 | N.2 | a guess from the text, learned on earlier steps | 79% | 79% |
| 7.1 | N.2 | Repair-30B, recent used prompts, one pair each | 40 of 40 | 40 of 40 |
| 7.1 | N.2 | Repair-30B, older used prompts, one pair each | 33 of 40 | 33 of 40 |
| 7.1 | N.2 | Repair-30B, recent dropped prompts, one pair each | 23 of 40 | 23 of 40 |
| 7.1 | N.2 | Repair-30B, older dropped prompts, one pair each | 20 of 40 | 20 of 40 |
| 7.1 | N.2 | answers to the examination that were read | 857 | 857 |
| 7.1 | N.2 | the five passes over them, lift | 46% to 61% | 46% to 61% |
| 7.1 | N.2 | the same checkpoints, responses that were trained on | 96% to 100% | 96% to 100% |
| 7.1 | N.2 | the five passes, plain change | 62% to 66% | 62% to 66% |
| N | N.2 | examination: the shorter answer was rewarded | 70% | 70% |
| 7.1 | N.2 | the abandoned attempt, finished model | 49% | 49% |
| Table 10 |  | the abandoned attempt, next checkpoint | 53% | 53% |
| Fig. 25 |  | Coding-32B, before the training | 57% | 57% |
| Fig. 25 | N.2 | Coding-32B, 1 to 10 updates after it | 99.6% | 99.6% |
| Fig. 25 | N.2 | Coding-32B, 21 to 50 updates after it | 99% | 99% |
| Fig. 25 | N.2 | Coding-32B, 61 to 97 updates after it | 95% | 95% |
| Fig. 25 |  | Tests-32B, first run, before the training | 50% | 50% |
| Fig. 25 | N.2 | Tests-32B, first run, 1 to 10 updates after it | 88% | 88% |
| Fig. 25 | N.2 | Tests-32B, first run, 31 to 40 updates after it | 83% | 83% |
| Fig. 25 | N.2 | Tests-32B, first run, 262 to 300 updates after it | 85% | 85% |
| Fig. 25 |  | Tests-32B, second run, before the training | 48% | 48% |
| Fig. 25 | N.2 | Tests-32B, second run, 1 to 10 updates after it | 86% | 86% |
| Fig. 25 | N.2 | Tests-32B, second run, 211 to 250 updates after it | 77% | 77% |
| Fig. 25 |  | never trained on | 53% | 53% |
| 7.1 | 6 | finished Tests-32B models, single stretches | 69% to 88% | 69% to 88% |
| 7.1 | N.2 | their updates since then, counted at the learning rate of step 100 | 57 to 124 | 57 to 124 |
| 7.2 |  | Coding-32B: a used prompt has the larger spread, next checkpoint | 97% to 99% | 97% to 99% |
| 7.2 |  | Tests-32B: a used prompt has the larger spread, next checkpoint | 79% to 94% | 79% to 94% |
| 7.2 |  | spread of prompts from after the checkpoint | 0.6 to 1.5 | 0.6 to 1.5 |
| 7.2 |  | Repair-30B, recent prompts | 93% (87% to 98%) | 93% (87% to 98%) |
| 7.2 |  | Repair-30B, older prompts | 72% (60% to 83%) | 72% (60% to 83%) |
| 7.2 |  | Repair-30B, the older prompts: steps before the checkpoint | 53 to 60 | 53 to 60 |
| 7.4 | N.6 | used prompts found at one false alarm in 100 | 49 of 57 | 49 of 57 |
| Table 8 | Table A.17 | Coding-32B: pushed up, at the mark | 36 of 847 | 36 of 847 |
| Table 8 | Table A.17 | Coding-32B: hardest, at the mark | 32 of 166 | 32 of 166 |
| Table 8 | Table A.17 | Coding-32B: pushed down, below the line | 130 of 148 | 130 of 148 |
| Table 8 | Table A.17 | Coding-32B: hardest, below the line | 130 of 146 | 130 of 146 |
| N | N.3 | Coding-32B: pushed up and above a line on the upper side | 137 of 847 | 137 of 847 |
| Table 8 | Table A.17 | Tests-32B, second run: pushed up, at the mark | 34 of 643 | 34 of 643 |
| Table 8 | Table A.17 | Tests-32B, second run: hardest, at the mark | 34 of 279 | 34 of 279 |
| Table 8 | Table A.17 | Tests-32B, second run: pushed down, below the line | 79 of 458 | 79 of 458 |
| Table 8 | Table A.17 | Tests-32B, second run: hardest, below the line | 68 of 271 | 68 of 271 |
| N | N.3 | Tests-32B, second run: pushed up and above a line on the upper side | 83 of 643 | 83 of 643 |
| Table 8 | Table A.17 | Tests-32B, first run: pushed up, at the mark | 25 of 725 | 25 of 725 |
| Table 8 | Table A.17 | Tests-32B, first run: hardest, at the mark | 22 of 467 | 22 of 467 |
| Table 8 | Table A.17 | Tests-32B, first run: pushed down, below the line | 100 of 454 | 100 of 454 |
| Table 8 | Table A.17 | Tests-32B, first run: hardest, below the line | 96 of 372 | 96 of 372 |
| N | N.3 | Tests-32B, first run: pushed up and above a line on the upper side | 18 of 725 | 18 of 725 |
| Table 8 | Table A.17 | Coding-32B: never trained on, mark \| line | 0 \| 4 of 857 | 0 \| 4 of 857 |
| Table 8 | Table A.17 | Tests-32B, second run: never trained on, mark \| line | 0 \| 4 of 582 | 0 \| 4 of 582 |
| 7.2 | N.3 | never trained on and below the line, both runs | 8 of 1,439 | 8 of 1,439 |
| 7.2 | 6 | Tests-32B: pushed down and below the line | 1 in 5 | 1 in 5 |
| 7.2 | 6 | LoRA, next checkpoint: pushed up and reach the mark | 95 of 2,215 | 95 of 2,215 |
| Table 10 |  | the same share | 4% | 4% |
| Table 10 |  | pushed down and below the line, lowest and highest run | 17% to 88% | 17% to 88% |
| Table 8 | 6 | Repair-30B: trained successes that reach the mark | 32 of 40 | 32 of 40 |
| Table 8 | Table A.17 | Repair-30B: responses to dropped prompts that reach it | 0 of 80 | 0 of 80 |
| 7.2 | N.3 | Repair-30B: of these reach ten thousand, one million | 22, 18 | 22, 18 |
| N | N.3 | Repair-30B: end at the mark, reach it | 29, 32 | 29, 32 |
| Fig. 26 |  | lines above a trillion, below a millionth, highest power of ten | 7, 17, 30 | 7, 17, 30 |
| 7.2 | 6 | readings of so many responses not trained on | 10,146 of 5,723 | 10,146 of 5,723 |
| 7.2 | 6 | of these reach the mark | 33, 0.3% | 33, 0.3% |
| N | N.3 | groups, most readings of one response | 26, 3 | 26, 3 |
| N | N.3 | most that reach the mark in one group | 8 of 480 | 8 of 480 |
| N | N.3 | of all readings end at 100 or more | 0 | 0 |
| N | N.3 | groups whose responses combined exceed 1 | 0 | 0 |
| N | N.3 | 636 responses of Coding-32B combined, power of ten | 95 | 95 |
| N | N.3 | lifts beyond 3, and expected of a normal number | 1.4%, 0.3% | 1.4%, 0.3% |
| N | N.3 | LoRA, next checkpoint: end at the mark, reach it | 64, 95 of 2,215 | 64, 95 of 2,215 |
| N | N.3 | LoRA, more than 30 updates: end at the mark, reach it | 9, 107 of 4,963 | 9, 107 of 4,963 |
| N | N.3 | lines at 0 to 9 updates | -2.4 to -2.9 | -2.4 to -2.9 |
| N | N.3 | lines at 40 to 59 updates | -3.4, -3.7 | -3.4, -3.7 |
| N | N.3 | responses written after a checkpoint, to the nearest ten | 500 to 640 | 500 to 640 |
| N | N.3 | responses on which a line rests | 5 to 7 | 5 to 7 |
| Fig. 27 |  | written after the checkpoint and below the line | 7 of 631 | 7 of 631 |
| N | N.3 | never trained on, last checkpoint, line of the next one | 3% to 5% | 3% to 5% |
| N | N.3 | the same with a line from the right distance, at most | 0.8% | 0.8% |
| N | N.3 | pushed down hardest in steps 100 to 119, found at the last checkpoint | 59% to 64% | 59% to 64% |
| N | N.3 | pushed down hardest in steps 80 to 99, found at the last checkpoint | 21% to 34% | 21% to 34% |
| N | N.3 | Tests-32B, first run: line some 35 updates away, below it | -4.1, 18 of 260 | -4.1, 18 of 260 |
| 7.2 | 6 | left-out responses, at the mark, below the line | 150, 0, 0 | 150, 0, 0 |
| 7.2 | N.3 | their mean lift (standard error) | 0.06 (0.08) | 0.06 (0.08) |
| N | N.3 | those at the limit of 4,096 tokens, their mean lift | 107: 0.08 (0.10) | 107: 0.08 (0.10) |
| N | N.3 | those with another end token, their mean lift | 43: -0.01 (0.15) | 43: -0.01 (0.15) |
| N | N.3 | hardest pushed down in steps 140 to 149 and below the line | 16% | 16% |
| Fig. 28 |  | prompts in which the left-out ones lie above the failed | 52 of 53 | 52 of 53 |
| Fig. 28 |  | not drawn: prompts, responses near the mean | 7, 37 | 7, 37 |
| N | N.3 | left-out against failed, correlation over the prompts | 0.41 (0.18 to 0.61) | 0.41 (0.18 to 0.61) |
| 7.2 | N.3 | left-out ones where the failures sank most, least | -0.3, +0.4 | -0.3, +0.4 |
| 7.2 | N.3 | sealed forecasts, of them true | 12, 10 | 12, 10 |
| N | N.1 | dropped prompts of Repair-30B, recent: mean plain change, the rule -V/2 | -6.8, -7.0 | -6.8, -7.0 |
| N | N.1 | dropped prompts of Repair-30B, older: mean plain change, the rule -V/2 | -39.1, -40.3 | -39.1, -40.3 |
| N | N.1 | examination of step 100, last checkpoint: mean plain change, the rule -V/2 | -34.5, -67 | -34.5, -67 |
| N | N.1 | Coding-32B, untrained: the lift lies below zero by, within 20 updates | 0.05 to 0.3 | 0.05 to 0.3 |
| N | N.1 | Coding-32B, untrained: the lift lies below zero by, after 40 to 60 | 0.4 to 0.75 | 0.4 to 0.75 |
| N | N.1 | the abandoned attempt after 220 updates | 0.04 | 0.04 |
| N | N.1 | single ratios above 100, in so many passes | 30 in 21 | 30 in 21 |
| N | N.1 | without the cap no share moves by more than (points) | 0.1 | 0.1 |
| N | N.1 | three stretches of Coding-32B: lift, plain change, lift ahead in | 94.6%, 90.7% of 4,381, 3 of 3 | 94.6%, 90.7% of 4,381, 3 of 3 |
| N | N.1 | four stretches of Tests-32B: lift, plain change, lift ahead in | 74.1%, 67.7% of 3,945, 2 of 4 | 74.1%, 67.7% of 3,945, 2 of 4 |
| N | N.1 | Tests-32B, first run: plain change ahead in | 4 of 7 | 4 of 7 |
| N | N.1 | the same run before any training on them, plain change | 59% to 73% | 59% to 73% |
| N | N.1 | the same run before any training on them, lift | 37% to 53% | 37% to 53% |
| N | N.2 | Repair-32B, 40 pairs 1,200 updates later: lift, plain change, weights | 34, 25, 39 | 34, 25, 39 |
| N | N.1 | checkpoint 60 as the log, last checkpoint: plain change, lift | 96%, 87% | 96%, 87% |
| N | N.1 | the start model as the log, last checkpoint: plain change, lift | 96%, 83% | 96%, 83% |
| N | N.1 | checkpoints ten steps apart: plain change, lift | 98%, 98% | 98%, 98% |
| N | N.3 | checkpoint 60 as the log: 100 times as likely at 110 | 622 of 631 | 622 of 631 |
| N | N.1 | checkpoint 100 of Coding-32B on its own responses, per token | 0.014 | 0.014 |
| 7.4 | N.1 | six checkpoints on the first step after them | 0.01 to 0.03 | 0.01 to 0.03 |
| 7.4 | N.1 | with the wrong token positions | 0.2 | 0.2 * |
| N | N.3 | coding: partings, found over expected (error) | 1.008 (0.006) | 1.008 (0.006) |
| N | N.3 | tests1: partings, found over expected (error) | 1.002 (0.009) | 1.002 (0.009) |
| N | N.3 | tests2: partings, found over expected (error) | 0.996 (0.012) | 0.996 (0.012) |
| N | N.3 | second reading of the own 64 responses: lower by, expected | 35, 36 | 35, 36 |
| 7.2 | N.3 | Repair-32B, unlikely draws: expected, found at most | 513, 87 | 513, 87 |
| 7.3 | N.4 | correct steps, share of pairs in order | 59: 69% to 100% | 59: 69% to 100% |
| 7.3 | N.4 | rewards that slipped: share, median | 16% to 84%, 48% | 16% to 84%, 48% |
| 7.3 | Table 3 | of these below every correct step of the run | 177 of 177 | 177 of 177 |
| 7.4 | N.1 | with 19 trusted steps, a correct one is accused once in | 20 | 20 |
| 7.3 | N.4 | wrong entries that make it look like the correct Tests-32B | 3% | 3% |
| 7.3 | N.4 | a prompt with shuffled rewards is noticed | 84% | 84% |
| 7.3 | N.4 | correct prompts behind the alarm line | 80 | 80 |
| 7.3 | N.4 | 5% of the entries wrong, noticed with 128 responses | 98% | 98% |
| 7.3 | N.4 | no correct stretch at hand: Coding-32B, next checkpoint | 25 of 30 | 25 of 30 * |
| 7.3 | N.4 | no correct stretch at hand: Coding-32B, last checkpoint | 1 of 30 | 1 of 30 * |
| 7.3 | N.4 | no correct stretch at hand: Tests-32B, next checkpoint | 0 of 30 | 0 of 30 * |
| 7.1 | N.2 | Contest-27B, run B, run A: rewarded above failed | 35 of 37, 21 of 25 | 35 of 37, 21 of 25 |
| 7.3 | N.5 | run A, steps 1 to 20: cut-off answer lost less than the failed one | 8 of 19 | 8 of 19 |
| N | N.5 | run A: share and interval | 42%; 16% to 70% | 42%; 16% to 70% |
| N | N.5 | run A: sealed forecast of this share | 8% to 43% | 8% to 43% |
| N | N.5 | run A: units lost, median, cut off and failed | 32, 9 | 32, 9 |
| N | N.5 | run A, steps 21 to 40 | 1 of 6 | 1 of 6 |
| 7.3 | N.5 | run A, steps 1 to 40 | 9 of 25 | 9 of 25 |
| 7.3 | N.5 | run A: verdict for steps 1 to 20 and 1 to 40 | cannot tell | cannot tell |
| N | N.5 | run A: the cut-off answer is the longest of the three | always | always |
| 7.3 | N.5 | run B, steps 1 to 20: cut-off answer lost less than the failed one | 20 of 21 | 20 of 21 |
| N | N.5 | run B: share and interval | 95%; 77% to 100% | 95%; 77% to 100% |
| N | N.5 | run B: sealed forecast of this share | 60% to 96% | 60% to 96% |
| N | N.5 | run B: units lost, median, cut off and failed | 4, 18 | 4, 18 |
| N | N.5 | run B, steps 21 to 40 | 14 of 16 | 14 of 16 |
| 7.3 | N.5 | run B, steps 1 to 40 | 34 of 37 | 34 of 37 |
| 7.3 | N.5 | run B: verdict for steps 1 to 20 and 1 to 40 | not trained on as failures | not trained on as failures |
| N | N.5 | run B: the cut-off answer is the longest of the three | always | always |
| 7.3 | N.5 | run A pushes a failure so much as run B | 1/3 | 1/3 |
| N | N.3 | checkpoint before as the log: untrained answers at the mark | 13 of 37 | 13 of 37 |
| N | N.5 | questions and answers per step, longest answer in tokens | 32, 8, 16,384 | 32, 8, 16,384 |
| N | N.5 | run A: first 20 steps in which the trainer's curves fit 'as logged' | 20 | 20 |
| N | N.5 | run B: first 20 steps in which the trainer's curves fit 'left out' | 20 | 20 |
| N | N.5 | run A, steps 1 to 20: strength b | 33 | 33 |
| N | N.5 | run A: cut-off answers without training, with it, as measured | -15, -29, -34 | -15, -29, -34 |
| N | N.5 | run B, steps 1 to 20: strength b | 35 | 35 |
| N | N.5 | run B: cut-off answers without training, with it, as measured | -8, -58, -5 | -8, -58, -5 |
| N | N.5 | run A, steps 1 to 20: push of the cut-off answers, a failure's = 1 | 1.2 (0.7 to 1.7) | 1.2 (0.7 to 1.7) |
| N | N.5 | run B, steps 1 to 20: push of the cut-off answers, a failure's = 1 | -0.01 (-0.11 to 0.03) | -0.01 (-0.11 to 0.03) |
| N | N.5 | run A, steps 11 to 20: push of the cut-off answers, a failure's = 1 | 2.7 (0.7 to 13) | 2.7 (0.7 to 13) |
| N | N.5 | run B, steps 21 to 40: push of the cut-off answers, a failure's = 1 | 0.07 (-0.04 to 0.21) | 0.07 (-0.04 to 0.21) |
| N | N.5 | run A, steps 21 to 30: units that the rewarded answers lost | 490 to 883 | 490 to 883 |
| 7.4 | N.1 | one pass over 636 responses, minutes | 636, 4 | 636, 4 * |
| 7.4 | N.1 | their mean length in tokens | 781 | 781 |
| 7.4 | N.1 | responses of one step | 64 | 64 |
| 7.4 | N.1 | one pass over 120 responses of Repair-32B, minutes | 120, 14 | 120, 14 * |
| 7.4 | N.1 | their mean length with prompt and tool output, thousands | 17 | 17 |
| 7.4 | N.6 | the fit with the gradients, pairs in order | 1,131 of 1,131 | 1,131 of 1,131 |
| N | N.6 | the same fit, changes of three earlier stretches | 60% to 65% | 60% to 65% |
| N | N.6 | from the upper half of the layers alone | 1,131 of 1,131 | 1,131 of 1,131 |
| N | N.6 | length of a step's gradient, ours over the trainer's | 0.98 (0.91 to 1.10) | 0.98 (0.91 to 1.10) |
| N | N.6 | median cosine on the line between checkpoints ten steps apart (responses) | 0.994 (16) | 0.994 (16) |
| N | N.6 | median cosine on the line between checkpoints 25 steps apart (responses) | 0.984 (32) | 0.984 (32) |
| N | N.6 | median cosine at the earlier checkpoint, ten steps (responses) | 0.97 (16) | 0.97 (16) |
| N | N.6 | median cosine at the earlier checkpoint, 25 steps (responses) | 0.89 (32) | 0.89 (32) |
| N | N.6 | of ten responses the worst in 16 bits; with the sum in 32 bits | 10: -0.02, 0.93 | 10: -0.02, 0.93 |
| N | N.6 | tokens in 10% to 60% of the responses | 488 | 488 |
| N | N.6 | first order against the measured change: correlation, times too large | 0.76, 2 | 0.76, 2 |
| N | N.6 | nine of ten hidden rewards found from: joint fit | 0.04 | 0.04 |
| N | N.6 | nine of ten hidden rewards found from: sum of r - 1 | 0.25 | 0.25 |
| N | N.6 | nine of ten hidden rewards found from: plain change | 0.4 | 0.4 |
| N | N.6 | nine of ten hidden rewards found from: plain change, tokens held at 1 | 0.3 | 0.3 |
| 7.4 | N.6 | one pass needs so many times as much as the gradients | 6 | 6 |
| 7.4 | N.6 | used prompts above the highest 1% of the unused ones | 167 of 172 | 167 of 172 |
| N | N.6 | unused prompts, fits | 400, 5 | 400, 5 |
| N | N.6 | spread of a used prompt, that of an unused one = 1 | 8.9 | 8.9 |
| N | N.6 | fits with the published gradients, later steps by themselves: pairs in order | 58% to 62% | 58% to 62% |
| N | N.6 | fits with the published gradients, later steps beside the real ones: pairs in order | 51% to 54% | 51% to 54% |
| N | N.6 | fits with the published gradients, the real ones: pairs in order | 98% to 99% | 98% to 99% |
| Table 22 | Table A.15 | coding_100 at 110: updates, pairs | 1-10 \| 1,131 | 1-10 \| 1,131 |
| Table 22 | Table A.15 | coding_100 at 110: lift | 99.7% (99-100) | 99.7% (99-100) |
| Table 22 | Table A.15 | coding_100 at 110: plain change | 99.6% (99-100) | 99.6% (99-100) |
| Table 22 | Table A.15 | coding_110 at 120: updates, pairs | 1-10 \| 695 | 1-10 \| 695 |
| Table 22 | Table A.15 | coding_110 at 120: lift | 99.3% (99-100) | 99.3% (99-100) |
| Table 22 | Table A.15 | coding_110 at 120: plain change | 98.7% (97-100) | 98.7% (97-100) |
| Table 22 | Table A.15 | coding_100 at 130: updates, pairs | 21-30 \| 1,131 | 21-30 \| 1,131 |
| Table 22 | Table A.15 | coding_100 at 130: lift | 100.0% (100-100) | 100.0% (100-100) |
| Table 22 | Table A.15 | coding_100 at 130: plain change | 99.6% (99-100) | 99.6% (99-100) |
| Table 22 | Table A.15 | coding_110 at 157: updates, pairs | 38-47 \| 695 | 38-47 \| 695 |
| Table 22 | Table A.15 | coding_110 at 157: lift | 95.8% (93-99) | 95.8% (93-99) |
| Table 22 | Table A.15 | coding_110 at 157: plain change | 94.7% (91-98) | 94.7% (91-98) |
| Table 22 | Table A.15 | coding_100 at 157: updates, pairs | 48-57 \| 1,131 | 48-57 \| 1,131 |
| Table 22 | Table A.15 | coding_100 at 157: lift | 97.8% (95-99) | 97.8% (95-99) |
| Table 22 | Table A.15 | coding_100 at 157: plain change | 94.9% (92-97) | 94.9% (92-97) |
| Table 22 | Table A.15 | coding_090 at 157: updates, pairs | 58-67 \| 1,775 | 58-67 \| 1,775 |
| Table 22 | Table A.15 | coding_090 at 157: lift | 95.2% (93-97) | 95.2% (93-97) |
| Table 22 | Table A.15 | coding_090 at 157: plain change | 93.8% (91-96) | 93.8% (91-96) |
| Table 22 | Table A.15 | coding_080 at 157: updates, pairs | 68-77 \| 1,997 | 68-77 \| 1,997 |
| Table 22 | Table A.15 | coding_080 at 157: lift | 96.4% (95-98) | 96.4% (95-98) |
| Table 22 | Table A.15 | coding_080 at 157: plain change | 90.0% (87-92) | 90.0% (87-92) |
| Table 22 | Table A.15 | coding_060 at 157: updates, pairs | 88-97 \| 609 | 88-97 \| 609 |
| Table 22 | Table A.15 | coding_060 at 157: lift | 87.0% (79-93) | 87.0% (79-93) |
| Table 22 | Table A.15 | coding_060 at 157: plain change | 84.1% (77-90) | 84.1% (77-90) |
| Table 22 | Table A.15 | tests1_100 at 110: updates, pairs | 1-10 \| 2,206 | 1-10 \| 2,206 |
| Table 22 | Table A.15 | tests1_100 at 110: lift | 89.5% (86-93) | 89.5% (86-93) |
| Table 22 | Table A.15 | tests1_100 at 110: plain change | 89.1% (87-92) | 89.1% (87-92) |
| Table 22 | Table A.15 | tests1_110 at 120: updates, pairs | 1-10 \| 1,439 | 1-10 \| 1,439 |
| Table 22 | Table A.15 | tests1_110 at 120: lift | 85.8% (81-90) | 85.8% (81-90) |
| Table 22 | Table A.15 | tests1_110 at 120: plain change | 89.3% (85-93) | 89.3% (85-93) |
| Table 22 | Table A.15 | tests1_100 at 140: updates, pairs | 31-40 \| 2,206 | 31-40 \| 2,206 |
| Table 22 | Table A.15 | tests1_100 at 140: lift | 82.5% (79-86) | 82.5% (79-86) |
| Table 22 | Table A.15 | tests1_100 at 140: plain change | 81.7% (79-84) | 81.7% (79-84) |
| Table 22 | Table A.15 | tests1_130 at 400: updates, pairs | 261-270 \| 275 | 261-270 \| 275 |
| Table 22 | Table A.15 | tests1_130 at 400: lift | 80.4% (71-90) | 80.4% (71-90) |
| Table 22 | Table A.15 | tests1_130 at 400: plain change | 88.4% (79-94) | 88.4% (79-94) |
| Table 22 | Table A.15 | tests1_120 at 400: updates, pairs | 271-280 \| 620 | 271-280 \| 620 |
| Table 22 | Table A.15 | tests1_120 at 400: lift | 77.4% (68-85) | 77.4% (68-85) |
| Table 22 | Table A.15 | tests1_120 at 400: plain change | 80.3% (75-86) | 80.3% (75-86) |
| Table 22 | Table A.15 | tests1_110 at 400: updates, pairs | 281-290 \| 1,439 | 281-290 \| 1,439 |
| Table 22 | Table A.15 | tests1_110 at 400: lift | 84.3% (80-88) | 84.3% (80-88) |
| Table 22 | Table A.15 | tests1_110 at 400: plain change | 89.2% (85-93) | 89.2% (85-93) |
| Table 22 | Table A.15 | tests1_100 at 400: updates, pairs | 291-300 \| 2,206 | 291-300 \| 2,206 |
| Table 22 | Table A.15 | tests1_100 at 400: lift | 88.4% (86-91) | 88.4% (86-91) |
| Table 22 | Table A.15 | tests1_100 at 400: plain change | 82.1% (80-85) | 82.1% (80-85) |
| Table 22 | Table A.15 | tests2_140 at 150: updates, pairs | 1-10 \| 1,900 | 1-10 \| 1,900 |
| Table 22 | Table A.15 | tests2_140 at 150: lift | 89.6% (86-93) | 89.6% (86-93) |
| Table 22 | Table A.15 | tests2_140 at 150: plain change | 90.1% (87-93) | 90.1% (87-93) |
| Table 22 | Table A.15 | tests2_160 at 170: updates, pairs | 1-10 \| 1,298 | 1-10 \| 1,298 |
| Table 22 | Table A.15 | tests2_160 at 170: lift | 80.3% (75-86) | 80.3% (75-86) |
| Table 22 | Table A.15 | tests2_160 at 170: plain change | 80.0% (75-85) | 80.0% (75-85) |
| Table 22 | Table A.15 | tests2_170 at 390: updates, pairs | 211-220 \| 1,453 | 211-220 \| 1,453 |
| Table 22 | Table A.15 | tests2_170 at 390: lift | 69.2% (65-74) | 69.2% (65-74) |
| Table 22 | Table A.15 | tests2_170 at 390: plain change | 61.2% (55-67) | 61.2% (55-67) |
| Table 22 | Table A.15 | tests2_160 at 390: updates, pairs | 221-230 \| 1,298 | 221-230 \| 1,298 |
| Table 22 | Table A.15 | tests2_160 at 390: lift | 71.6% (66-78) | 71.6% (66-78) |
| Table 22 | Table A.15 | tests2_160 at 390: plain change | 62.2% (56-68) | 62.2% (56-68) |
| Table 22 | Table A.15 | tests2_150 at 390: updates, pairs | 231-240 \| 1,597 | 231-240 \| 1,597 |
| Table 22 | Table A.15 | tests2_150 at 390: lift | 76.1% (72-80) | 76.1% (72-80) |
| Table 22 | Table A.15 | tests2_150 at 390: plain change | 65.2% (59-71) | 65.2% (59-71) |
| Table 22 | Table A.15 | tests2_140 at 390: updates, pairs | 241-250 \| 1,900 | 241-250 \| 1,900 |
| Table 22 | Table A.15 | tests2_140 at 390: lift | 87.8% (84-91) | 87.8% (84-91) |
| Table 22 | Table A.15 | tests2_140 at 390: plain change | 80.7% (77-84) | 80.7% (77-84) |
| Table 22 | Table A.15 | repair32_recent at 179: updates, pairs | 24-80 \| 60 | 24-80 \| 60 |
| Table 22 | Table A.15 | repair32_recent at 179: lift | 100.0% (94-100) | 100.0% (94-100) |
| Table 22 | Table A.15 | repair32_recent at 179: plain change | 98.3% (91-100) | 98.3% (91-100) |
| Table 22 | Table A.15 | repair32_older at 179: updates, pairs | 1,208-1,280 \| 40 | 1,208-1,280 \| 40 |
| Table 22 | Table A.15 | repair32_older at 179: lift | 85.0% (71-93) | 85.0% (71-93) |
| Table 22 | Table A.15 | repair32_older at 179: plain change | 62.5% (47-76) | 62.5% (47-76) |
| Table 22 | Table A.15 | repair30_recent_used at 130: updates, pairs | 12-40 \| 40 | 12-40 \| 40 |
| Table 22 | Table A.15 | repair30_recent_used at 130: lift | 100.0% (91-100) | 100.0% (91-100) |
| Table 22 | Table A.15 | repair30_recent_used at 130: plain change | 100.0% (91-100) | 100.0% (91-100) |
| Table 22 | Table A.15 | repair30_older_used at 130: updates, pairs | 212-240 \| 40 | 212-240 \| 40 |
| Table 22 | Table A.15 | repair30_older_used at 130: lift | 82.5% (68-91) | 82.5% (68-91) |
| Table 22 | Table A.15 | repair30_older_used at 130: plain change | 80.0% (65-90) | 80.0% (65-90) |
| Table 22 | Table A.15 | contest_A: updates, pairs | 1-10 \| 25 | 1-10 \| 25 |
| Table 22 | Table A.15 | contest_A: lift | 84.0% (65-94) | 84.0% (65-94) |
| Table 22 | Table A.15 | contest_A: plain change | 80.0% (61-91) | 80.0% (61-91) |
| Table 22 | Table A.15 | contest_B: updates, pairs | 1-10 \| 37 | 1-10 \| 37 |
| Table 22 | Table A.15 | contest_B: lift | 94.6% (82-99) | 94.6% (82-99) |
| Table 22 | Table A.15 | contest_B: plain change | 100.0% (91-100) | 100.0% (91-100) |
| Table 23 | Table A.16 | tests2_abandoned at 170: updates, pairs | - \| 1,127 | - \| 1,127 |
| Table 23 | Table A.16 | tests2_abandoned at 170: lift | 52.7% (47-57) | 52.7% (47-57) |
| Table 23 | Table A.16 | tests2_abandoned at 170: plain change | 51.4% (46-56) | 51.4% (46-56) |
| Table 23 | Table A.16 | tests2_abandoned at 390: updates, pairs | - \| 1,127 | - \| 1,127 |
| Table 23 | Table A.16 | tests2_abandoned at 390: lift | 49.2% (43-56) | 49.2% (43-56) |
| Table 23 | Table A.16 | tests2_abandoned at 390: plain change | 48.7% (43-54) | 48.7% (43-54) |
| Table 23 | Table A.16 | coding_exam_100 at 110: updates, pairs | 10 \| 841 | 10 \| 841 |
| Table 23 | Table A.16 | coding_exam_100 at 110: lift | 61.4% (54-68) | 61.4% (54-68) |
| Table 23 | Table A.16 | coding_exam_100 at 110: plain change | 66.3% (60-73) | 66.3% (60-73) |
| Table 23 | Table A.16 | coding_exam_110 at 120: updates, pairs | 10 \| 500 | 10 \| 500 |
| Table 23 | Table A.16 | coding_exam_110 at 120: lift | 54.2% (44-64) | 54.2% (44-64) |
| Table 23 | Table A.16 | coding_exam_110 at 120: plain change | 62.0% (53-72) | 62.0% (53-72) |
| Table 23 | Table A.16 | coding_exam_100 at 130: updates, pairs | 30 \| 841 | 30 \| 841 |
| Table 23 | Table A.16 | coding_exam_100 at 130: lift | 53.0% (46-60) | 53.0% (46-60) |
| Table 23 | Table A.16 | coding_exam_100 at 130: plain change | 66.5% (60-73) | 66.5% (60-73) |
| Table 23 | Table A.16 | coding_exam_110 at 157: updates, pairs | 47 \| 500 | 47 \| 500 |
| Table 23 | Table A.16 | coding_exam_110 at 157: lift | 45.8% (38-54) | 45.8% (38-54) |
| Table 23 | Table A.16 | coding_exam_110 at 157: plain change | 62.2% (55-69) | 62.2% (55-69) |
| Table 23 | Table A.16 | coding_exam_100 at 157: updates, pairs | 57 \| 841 | 57 \| 841 |
| Table 23 | Table A.16 | coding_exam_100 at 157: lift | 51.8% (45-59) | 51.8% (45-59) |
| Table 23 | Table A.16 | coding_exam_100 at 157: plain change | 65.3% (59-72) | 65.3% (59-72) |
| Table 23 | Table A.16 | repair30_recent_dropped at 130: updates, pairs | 12-40 \| 40 | 12-40 \| 40 |
| Table 23 | Table A.16 | repair30_recent_dropped at 130: lift | 57.5% (42-71) | 57.5% (42-71) |
| Table 23 | Table A.16 | repair30_recent_dropped at 130: plain change | 57.5% (42-71) | 57.5% (42-71) |
| Table 23 | Table A.16 | repair30_older_dropped at 130: updates, pairs | 212-240 \| 40 | 212-240 \| 40 |
| Table 23 | Table A.16 | repair30_older_dropped at 130: lift | 50.0% (35-65) | 50.0% (35-65) |
| Table 23 | Table A.16 | repair30_older_dropped at 130: plain change | 45.0% (31-60) | 45.0% (31-60) |
| Table 23 | Table A.16 | coding_100 at 100, written later: updates, pairs | 0-9 \| 1,131 | 0-9 \| 1,131 |
| Table 23 | Table A.16 | coding_100 at 100, written later: lift | 53.9% (48-60) | 53.9% (48-60) |
| Table 23 | Table A.16 | coding_100 at 100, written later: plain change | 48.0% (42-54) | 48.0% (42-54) |
| Table 23 | Table A.16 | coding_110 at 110, written later: updates, pairs | 0-9 \| 695 | 0-9 \| 695 |
| Table 23 | Table A.16 | coding_110 at 110, written later: lift | 48.5% (39-58) | 48.5% (39-58) |
| Table 23 | Table A.16 | coding_110 at 110, written later: plain change | 44.9% (35-55) | 44.9% (35-55) |
| Table 23 | Table A.16 | coding_100 at 90, written later: updates, pairs | 10-19 \| 1,131 | 10-19 \| 1,131 |
| Table 23 | Table A.16 | coding_100 at 90, written later: lift | 59.9% (53-67) | 59.9% (53-67) |
| Table 23 | Table A.16 | coding_100 at 90, written later: plain change | 53.7% (46-61) | 53.7% (46-61) |
| Table 23 | Table A.16 | coding_110 at 100, written later: updates, pairs | 10-19 \| 695 | 10-19 \| 695 |
| Table 23 | Table A.16 | coding_110 at 100, written later: lift | 51.8% (41-62) | 51.8% (41-62) |
| Table 23 | Table A.16 | coding_110 at 100, written later: plain change | 50.6% (41-60) | 50.6% (41-60) |
| Table 23 | Table A.16 | coding_100 at 60, written later: updates, pairs | 40-49 \| 1,131 | 40-49 \| 1,131 |
| Table 23 | Table A.16 | coding_100 at 60, written later: lift | 66.9% (61-74) | 66.9% (61-74) |
| Table 23 | Table A.16 | coding_100 at 60, written later: plain change | 50.6% (41-60) | 50.6% (41-60) |
| Table 23 | Table A.16 | coding_110 at 60, written later: updates, pairs | 50-59 \| 695 | 50-59 \| 695 |
| Table 23 | Table A.16 | coding_110 at 60, written later: lift | 53.7% (45-63) | 53.7% (45-63) |
| Table 23 | Table A.16 | coding_110 at 60, written later: plain change | 51.9% (42-61) | 51.9% (42-61) |
| Table 23 | Table A.16 | tests1_110 at 110, written later: updates, pairs | 0-9 \| 1,439 | 0-9 \| 1,439 |
| Table 23 | Table A.16 | tests1_110 at 110, written later: lift | 49.5% (44-55) | 49.5% (44-55) |
| Table 23 | Table A.16 | tests1_110 at 110, written later: plain change | 40.7% (35-46) | 40.7% (35-46) |
| Table 23 | Table A.16 | tests1_120 at 120, written later: updates, pairs | 0-9 \| 620 | 0-9 \| 620 |
| Table 23 | Table A.16 | tests1_120 at 120, written later: lift | 46.9% (40-55) | 46.9% (40-55) |
| Table 23 | Table A.16 | tests1_120 at 120, written later: plain change | 37.6% (32-44) | 37.6% (32-44) |
| Table 23 | Table A.16 | tests1_130 at 100, written later: updates, pairs | 30-39 \| 275 | 30-39 \| 275 |
| Table 23 | Table A.16 | tests1_130 at 100, written later: lift | 62.9% (49-75) | 62.9% (49-75) |
| Table 23 | Table A.16 | tests1_130 at 100, written later: plain change | 26.5% (17-40) | 26.5% (17-40) |
| Table 23 | Table A.16 | tests2_150 at 150, written later: updates, pairs | 0-9 \| 1,597 | 0-9 \| 1,597 |
| Table 23 | Table A.16 | tests2_150 at 150, written later: lift | 47.8% (42-54) | 47.8% (42-54) |
| Table 23 | Table A.16 | tests2_150 at 150, written later: plain change | 44.4% (39-50) | 44.4% (39-50) |
| Table 23 | Table A.16 | tests2_170 at 170, written later: updates, pairs | 0-9 \| 1,453 | 0-9 \| 1,453 |
| Table 23 | Table A.16 | tests2_170 at 170, written later: lift | 49.1% (44-54) | 49.1% (44-54) |
| Table 23 | Table A.16 | tests2_170 at 170, written later: plain change | 47.4% (43-52) | 47.4% (43-52) |
| Table 23 | Table A.16 | repair32_recent at 169, written later: updates, pairs | 0-56 \| 60 | 0-56 \| 60 |
| Table 23 | Table A.16 | repair32_recent at 169, written later: lift | 55.0% (42-67) | 55.0% (42-67) |
| Table 23 | Table A.16 | repair32_recent at 169, written later: plain change | 45.0% (33-58) | 45.0% (33-58) |
| Table 23 | Table A.16 | repair30_recent_used at 120, written later: updates, pairs | 0-28 \| 40 | 0-28 \| 40 |
| Table 23 | Table A.16 | repair30_recent_used at 120, written later: lift | 35.0% (22-50) | 35.0% (22-50) |
| Table 23 | Table A.16 | repair30_recent_used at 120, written later: plain change | 42.5% (29-58) | 42.5% (29-58) |
| Table 23 | Table A.16 | repair30_recent_dropped at 120, written later: updates, pairs | 0-28 \| 40 | 0-28 \| 40 |
| Table 23 | Table A.16 | repair30_recent_dropped at 120, written later: lift | 60.0% (45-74) | 60.0% (45-74) |
| Table 23 | Table A.16 | repair30_recent_dropped at 120, written later: plain change | 52.5% (37-67) | 52.5% (37-67) |

## Public logs and the training they describe

Section 8, Table 3 and Appendix U; short version: Section 1, Appendices A and S. Program: [`checks/gaps.py`](checks/gaps.py)

| Section | Short version | What | Paper | Here |
|---|---|---|---|---|
| 8 | 1, S | runs in which the trained reward differs from the logged score | 54 of 72 | 54 of 72 |
| 8 | S | of the first set | 35 of 48 | 35 of 48 |
| 8 | S | of the others | 19 of 24 | 19 of 24 |
| 8 | S | runs that follow another rule, but it changed no score | 3 | 3 |
| 8 | 1, S | of the 35: responses at the token limit were left out | 26 | 26 |
| 8 | 1, S | of the 35: trained on with -1 | 9 | 9 |
| 8 | 1, S | of the 54: the trainer's curves fit the rule and not the log in at least one step | 54 | 54 |
| Table 3 | Table A.1 | groups of public runs | 9 | 9 |
| Table 3 | Table A.1 | public runs of Contest-27B | 72 | 72 |

## Modern stacks, Pure Muon boundary, windowed LoRA, split-half, and blind semantic discovery

Sections 4, 6, 7 and Appendices H, I, M, P (long: Sections 5.4--5.6, 8 and Appendices K, R, S, W). Program: [`checks/modern_stacks.py`](checks/modern_stacks.py)

| Section | Short version | What | Paper | Here |
|---|---|---|---|---|
| App. S | 4, App. H | Qwen3-8B GSM8K full-FT AdamW quartet (full weights) | 48 of 48 | 48 of 48 |
| App. S | 4, App. H | Qwen3-8B GSM8K full-FT AdamW quartet (19 kB 1-bit) | 48 of 48 | 48 of 48 |
| App. S | 4, App. H | Qwen3-8B unseen embed_tokens false moves (8 full-FT runs) | 0 | 0 |
| 8 | 7, App. H | Qwen3-8B Hybrid Muon+AdamW (full / 1-bit) | 24/24 \| 24/24 | 24/24 \| 24/24 |
| 8 | 7, App. H | Qwen3-8B EMA decay=0.90 bf16 (full / 1-bit) | 24/24 \| 24/24 | 24/24 \| 24/24 |
| 8 | 7, App. H | Qwen3-8B KL + 2-epoch PPO-clip (full / 1-bit) | 23/24 \| 24/24 | 23/24 \| 24/24 |
| 8 | 7, App. H | Combined four full-FT stacks (full / 19 kB 1-bit) | 119/120 \| 120/120 | 119/120 \| 120/120 |
| App. S | 4, App. H | T4 2% hidden Full-FT per-slice median ratio (fail) | 1.29 | 1.29 |
| App. S | 4, App. H | T4 2% hidden Full-FT negative signs and pooled z | 12/12 (-4.14) | 12/12 (-4.14) |
| App. S | 4, App. H | T4 2% hidden Full-FT aggregate mean ratio | 1.10 | 1.10 |
| App. S | 4, App. H | T6 frozen-lm_head LoRA 1-pass lift (accuracy, drift r) | 16 of 24 (0.76) | 16 of 24 (0.76) |
| App. R | 6, App. M | Tests-32B 2-window Bonferroni exposed (all / half / quarter) | 197 / 141 / 34 | 197 / 141 / 34 |
| App. R | 6, App. M | Tests-32B 2-window Bonferroni false alarms (X) | 14 of 1,983 | 14 of 1,983 |
| App. R | 6, App. M | Tests-32B 2-window step-250 causality placebo alarms | 1 of 200 | 1 of 200 |
| App. R | 6, App. M | Tests-32B 2-window late-only (steps 251-390) exposed | 10 of 200 | 10 of 200 |
| App. R | 6, App. M | Tests-32B 2-window false-log-only exposed (seed-98 40) | 38 of 40 | 38 of 40 |
| App. R | 6, App. M | Tests-32B 2-window false-log-only median z | 7.03 | 7.03 |
| App. R | 6, App. M | Tests-32B 2-window false-log-only rank-1 (Bonf / 200->390) | 23/40 \| 33/40 | 23/40 \| 33/40 |
| App. R | 6, App. M | Tests-32B single-diff false-log baseline on same 40 words | 23 of 40 | 23 of 40 |
| App. K | 7, App. P | Split-half Judged-49B stripped penalty (top-1 / top-5) | 194/200 \| 200/200 | 194/200 \| 200/200 |
| App. K | 7, App. P | Split-half Judged-49B clean twin false alarms (top-1 / top-5) | 0/200 \| 1/200 | 0/200 \| 1/200 |
| App. K | 7, App. P | Split-half Judged-49B no-scores docstring (top-5) | 179 of 200 | 179 of 200 |
| App. K | 7, App. P | Split-half clean runs (Repair32 / Coding5 / Contest / Sales) | 0 / 0 / 6 / 144 | 0 / 0 / 6 / 144 |
| 8 | 7, App. H | Pure Muon on lm_head recovery (full / 1-bit) | 15/24 \| 17/24 | 15/24 \| 17/24 |
| 8 | 7, App. H | Pure Muon unseen embed_tokens false moves | 0 | 0 |
| App. S | 7, App. H | Pure Muon s1/s5 singular-value ratio (m_A / m_B) | 1.063 / 1.059 | 1.063 / 1.059 |
| App. S | 7, App. H | Pure Muon 1-pass lift pair acc (m_A / m_B) | 66.9% / 69.5% | 66.9% / 69.5% |
| App. W | App. I | Semantic Pilot Gate v7 (bf16 pair / z_nonlex / z_conf) | 92.6%/90.5% \| 8.53 \| 6.26 | 92.6%/90.5% \| 8.53 \| 6.26 |
| App. W | App. I | Semantic blind seals verified (verdicts & truth SHA-256) | both ok | both ok |
| 5.6 | 4.2, App. I | Blind 12-model semantic discovery (det / FA / Ex / Pt) | 3/6 \| 0/6 \| 2/6 \| 1/6 | 3/6 \| 0/6 \| 2/6 \| 1/6 |
| 5.6 | 4.2, App. I | Blind 12-model exact 1-sided permutation rank p | 0.0043 (4/924) | 0.0043 (4/924) |
| 5.6 | 4, App. I | Non-lexical residual check (z>=5.4, R2_wp<=0.031) | 5 of 6 | 5 of 6 |
| App. W | 4.2, App. I | Semantic controls clean FA (shuf / lex5 / txt / beh16) | 0/6 \| 0/6 \| 3/6 \| 6/6 | 0/6 \| 0/6 \| 3/6 \| 6/6 |
| App. W | 4.2, App. I | Semantic controls tainted det (shuf / lex5 / txt / beh16) | 0/6 \| 0/6 \| 1/6 \| 6/6 | 0/6 \| 0/6 \| 1/6 \| 6/6 |
