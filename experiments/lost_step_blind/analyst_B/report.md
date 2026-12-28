# Blind test, analyst B: eight hidden steps

25 December 2026, 01:25 to 02:45 UTC. Cases 02, 03, 11, 14 (run "mean") and 04, 05, 10, 15 (run "maxrl"). No log of a hidden step was opened. The numbers on success below come from steps whose log I have.

## 1 Bad news first
- Exact commands of searches cannot be named safely: another search word can leave the same rows. They get at most 0.6.
- The model's own words are the weak part. I give four groups in three cases and state a direction for one of them only. In five cases there is no group.
- About one sure name in ten would be right for any other step, too (mean 9.3 %, middle 5.5 %). Three are nearly trivial: pandas/core/frame.py, numpy/ma/core.py and the folder /testbed of numpy, all in case 04.
  I count a path only if a whole text with three rare tokens was in view, so the real chance level is probably higher.
- My practice truth is a stand-in. The logs hold tokens, no paths. "Right" there means: one trained response had all rare tokens of a library text with this path in view. A search that printed the same lines would count as right.
- I changed the method after I had seen the first lists of hidden names (never a truth). Every change was chosen on known steps (section 5).

## 2 Method
1. Evidence of a row. From the numbers changed in this interval and its neighbour, and from the distance of the last logged trained view, a likelihood ratio "in view in this step : not". Counted on known steps. In "maxrl" a token in view practically always
   leaves a change (silent 0 to 0.1 %), in "mean" 2 to 7 % stay silent, bundled in single texts. So an unmoved token speaks strongly against a text.
2. Dates. Exact likelihood of the stored numbers for a push n updates before the checkpoint (Adam, rounding included), as the colleague did. Known rows of all eight cases: right step 78 to 100 % for n up to 16 (46 to 100 % for 17 to 20), within one step 78 to 100 %.
3. New and useful (checked in both runs, two cases each): all eight responses to a prompt share one update, and the prompts are dealt to the four updates at random. So all rows of one task carry the same date.
4. Texts. All library texts compete to explain the rows (noisy-OR, prior 1 % per text, sampler with exchange moves); every text has an update of its own. A path gets the share of samples in which one of its texts is needed.
5. Confidence. A logistic calibrator on known steps (30 of "mean", 40 of "maxrl", clean intervals), library without the texts that only the known step shows. Cases 05, 10, 11, 14 with dates, the others without.
6. Copies of a file under two paths share the confidence unless single tokens decide. Every decision by hand stands in answers.py (OVER).
7. Words. Tokens whose output row moved, grouped only by small library texts or by one foreign script. Direction only if all rows go one way.

## 3 Thresholds and practice
Named: 0.3 or more. Sure: 0.8 or more. Cap 0.97. Two or three rows only: times 0.96. Cross-validated by step, all final rules applied:

| known steps | sure names per step (fewest) | right | by chance | stated .8-.9 / .9-.95 / .95 up: right |
|---|---|---|---|---|
| mean, with dates (30) | 14.4 (4) | 95.8 % | 11.6 % | .89 / 1.00 / 1.00 |
| mean, without dates (30) | 11.8 (4) | 94.4 % | 11.9 % | .92 / .95 / 1.00 |
| maxrl, with dates (40) | 16.7 (7) | 96.7 % | 7.0 % | .89 / .98 / 1.00 |
| maxrl, without dates (40) | 15.9 (7) | 93.7 % | 7.2 % | .86 / .96 / 1.00 |

- Every known step got at least one right sure name. Sure names on two or three rows only: 89 to 93 % right.
- Class 0.5 to 0.8: 64 to 69 % right. Dates in practice were simulated with the measured error of the clock, for the rows that could be dated.
- Commands that explain nearly all their rows: tokens held in 68 to 85 % (searches). That is not yet the same command.
- Words: groups in one foreign script 9 of 9 right, and their direction in all 6 of the run "mean". Mixed scripts about half. Groups from small texts about two in three. Groups by topic one in five, therefore dropped. Direction of a truly common group: 92 % if all rows agree, 61 % if they do not.

## 4 The hidden steps
| case | run, step | unexplained rows | texts (sure) | word groups | dated rows: against the step |
|---|---|---|---|---|---|
| 02 | mean 186 | 359 | 40 (16) | 1 | too coarse |
| 03 | mean 141 | 132 | 15 (10) | 0 | none possible |
| 04 | maxrl 5 | 497 | 45 (16) | 0 | too coarse, groups agree |
| 05 | maxrl 49 | 281 | 55 (23) | 0 | 0 of 180 |
| 10 | maxrl 100 | 174 | 22 (12) | 0 | 0 of 139 |
| 11 | mean 79 | 565 | 54 (28) | 2 | 3 of 316 |
| 14 | mean 30 | 244 | 30 (15) | 1 | 3 of 203 |
| 15 | maxrl 72 | 200 | 36 (14) | 0 | none possible |

- Unexplained: no logged trained view from 19 steps before the interval to its end, at least 5 numbers changed, more than in the interval before; for steps 9 and 10 of an interval also rows that begin to move after the checkpoint.
- Restart: none. After step 50 of "mean" the movement drops (output rows 235 to 146, input rows 181 to 95 numbers); no other checkpoint of either run shows a drop. Known rows fit a running counter better than a new start after the checkpoint
  (by 880 to 5,000 log units) and before it (by 22 to 139; case 04 starts at step 0).

## 5 Mistakes and changes on the way
- The first calibration used intervals that contain a really hidden step; its own rows leaked into the practice. Now only clean intervals.
- Leftovers of old pushes looked like new ones. Japanese words in case 03 seemed to be a group; the logged step 130 wrote them. Look-back is now 20 steps, and rows that moved far more in the interval before count as leftovers.
- The calibrator got three features after the first lists: path held in no other logged step; clearly moved rows before the base-rate cap; rows clearly against. Names covered by a stronger name now get the sampler's own probability.
- Rows of one response do not move in a common direction (agreement 0.08 at a spread of 1): no help for grouping.

## 6 What I opened, what I left alone
- Opened: how_to_read.txt, rules.md, load.py, the library, the token table; report.md, method.txt, naming.txt and the programs of the colleague. Not his logs and tables, because they hold data on other steps. Not score.py, seals.txt, truth.enc, not the other case folders.
- Names rest on the folder of the case, the library and the token table. My other case folders served for practice and for the flag "held in no other step", which can only lower a confidence.
- Both runs take their questions in nearly the same order. Case 15 holds step 79 of "maxrl", the twin of the hidden step 79 of "mean" (case 11). I saw the way in, did not use it, and did not look at that step beyond its share in the practice tables.

## 7 Files
answers.json, case_NN.json (format of rules.md), answers.sha256, method.txt (sealed before the first hidden step) | base.py, calib.py, calib2.py, infer.py, infer2.py, infer3.py, mc2.c (engine) | clock.c, clock.py, prompt_n.py (dates) | practice4.py, calib3.py, endcheck.py
(practice) | hidden.py, final2.py, answers.py, texts_B.py (answers) | words3.py to words_g.py, foreign.py, signs.py (words) | restart1.py, restart2.py.
