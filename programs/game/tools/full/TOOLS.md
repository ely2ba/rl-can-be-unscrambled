# Tools for the families c and d: all weights trained, one save every ten steps

**Run.** `python read_case.py <case folder> [--set answers.npy]` writes `reading.npz` into the case folder. `python read_receipt.py <case folder> <receipt.npz> [--set answers.npy]` does the same from two bits a word and save; it writes `reading_receipt.npz` beside the receipt.
Both need numpy and torch, one thread, under 2 GB, 10 to 60 seconds. Keep both programs in one folder. `answers.npy` holds numbers of answers or a true/false array; the program then prints what these answers say together.

**Two witnesses.** (1) The output matrix has a row for every word; it moves with the pay of the answers that wrote the word. All answers are solved for at once, each gets its own unknown, whatever the log says of it. (2) The input table has a row for every word, too; it moves only if the word stood in a text that was trained.

**The log here.** `part` 0 = own words, 2 = words in view that can prove something (see `rule.json`), weight 0. Thinking and the rest are not split: `mask` is 0 for all answers, `thinking` and `rest` in the reading are NaN. How pay is made from grades stands in `rule.json`; its part `reader` holds the constants of the programs.

## `reading.npz`: one entry for each answer, in the order of the log
- `pay`: read pay in units of a success, minus the mean of its question (weighted with 1 / error^2). NaN: no trained word, or an error above .6.
- `claim`: what the log's grades say `pay` should be, centred in exactly the same way. **Compare `pay` with `claim`**, not with your own "grade minus mean". Grades are used for this and for the scale, for nothing else. NaN for excluded answers.
- `error`: usual error of `pay`. Tested on honest cases: (pay - claim) / error has a mean square of .85 to 1.1; above 2 lie 2.7 %, above 3 .2 %, above 4 about .01 % of the trained answers. Use 1 / error^2 as weight.
- `pay_not_centred`: the same before the mean of the question is taken off.
- `own_rows_moved`, `own_rows_still`: for the question of this answer (the same number for all its answers): of the words that this question alone had in view, and whose input rows had stood still in the ten steps before, how many rows moved and how many didn't. Moved = more than 3 numbers of the row changed.

## What honest cases look like (17 of them, true grades known to the maker)
| | c, weights | c, receipt | d, weights | d, receipt |
|---|---|---|---|---|
| right one of two answers to a question named | .968 to .980 | .956 to .967 | .972 to .982 | .962 to .978 |
| correlation of `pay` and `claim` inside questions | .80 to .82 | .75 to .79 | .76 to .79 | .74 to .77 |
| real error of one reading (root mean square) | .31 to .34 | .35 to .38 | .33 to .36 | .35 to .39 |
| mean square of pay / error in a trained question, middle | 2.8 | 2.5 | 2.6 | 2.4 |
| the same in an untrained question; 1 % lie above | .4; 2.1 | .9; 3.4 | .4; 2.3 | .9; 3.8 |
| does pay - claim hang on a word (present or not, inside questions)? largest abs(z) among 5,000 to 8,000 words | 3.3 to 5.4 | 3.5 to 4.7 | 3.2 to 5.0 | 3.4 to 4.2 |
- Rows of trained questions: c 91 % moved, the rest got a push too small for 16 bits; d all moved. Rows of untrained questions: c about one in a thousand moved, d none. two thirds (c) and three quarters (d) of the questions have such a word; for the others only the pay speaks.

## Before you accuse
- A question whose answers all have the same grade gets pay 0: its rows stand still and its pay reads 0 although `trained` is true. That is the rule, not a finding.
- d: cut-off answers are not in the log. In 5 to 16 questions a case all listed answers are wrong and the question was trained a little all the same, because a cut-off answer had been marked right.
- c: a single moved row beside several still ones proves nothing (about 1 of 100 untrained questions has one). Ask for most of the rows.
- The last two steps have hardly arrived in the weights: fewer readings there. In d many short answers have none, too. The practice case of c lacks its last step in the log.
- Two bits a word read nearly as well as the full numbers, but untrained answers scatter more there.
