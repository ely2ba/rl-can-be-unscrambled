# The test of the two logs on a LoRA run whose output matrix stays fixed

Plan and programs were sealed on 25 Dec 2026 at 16:39:47 UTC (`plan.txt`, `plan.sha256`); the last adapter came at 16:42. Later decisions are marked **afterwards**.

## 1 Bad news first

1. **The main number misses the pass mark: cannot tell.** Tests-32B, second run (390 steps, 20,617 trained responses): 146 of 200 false logs exposed; 160 were needed.
2. **An auditor would do worse.** He has only the log that he doubts. With everything learned from the false log the test exposed 103 of 200 here (run-3: 195).
3. **On this run the texts alone beat the weights.** A judge that opens no weights, but has learned from the true log what a success looks like, exposed 200 of 200, and 181 if only a quarter of the
   successes were struck out (weights: 13). In the auditor's place (afterwards, 40 words) it exposed 40 if it learns without the suspected word, 0 if it learns from all; the weights 23.
4. **The two verdicts differ.** The second number passed: Coding-32B run-3 (97 steps, 4,179 trained responses) with 200 of 200. By the plan the paper may only name both.
5. **The paper's ten layers do not suffice on the main run.** All numbers here come from the last ten layers, 54 to 63. With layers 48 to 57 the main run gives 80 of 200 (run-3: 186).
6. **The exam's correction over time hurts here.** Without it 178 are exposed, with 14 false alarms instead of 17. The plan had fixed the version with it, so 146 counts. (Run-3: 200 both ways.)
7. **The false alarms come in a family.** 8 of the 17 accused true logs X are pieces of one line, `<file path="conftest.py">`, the trick that most responses of this run use.

## 2 The numbers

Start, last adapter and log only. Exposed, of 200 false logs: all / half / a quarter of the successes with the word struck out. Accused: questions about the true log that rang.

| | Tests-32B, second run (main) | Coding-32B run-3 (second) |
|---|---|---|
| first and last model | B = 0, step 390 | save 60, save 157 |
| responses in the log / trained | 24,960 / 20,617 | 6,208 / 4,179 |
| **exposed** | **146 / 56 / 13** | **200 / 169 / 68** |
| middle answer, standard errors | 4.0 / 2.2 / 1.2 | 8.8 / 4.7 / 2.5 |
| false entries, middle case | 459 / 233 / 115 | 93 / 48 / 23 |
| **X accused** | **17 of 1,983 (.86 %; .54 to 1.37)** | **4 of 2,027 (.20 %; .08 to .51)** |
| H; the log as it is | 15; 13 of 1,983 | 4; 13 of 2,027 |
| claimed pay stands out by | 33 standard errors | 34 |
| scatter of the words (should be 1) | 1.00 | 1.00 |
| **verdict by the pass marks** | **cannot tell** | **passed** |
| all learned from the false log | 103 of 200 (23 of the first 40) | 195 of 200 (38 of the first 40) |
| texts alone, learned from the true log, as many X accused | 200 / 199 / 181 | 158 / 33 / 7 |
| texts alone, learned from the false log without the suspected word's responses | 40 of the first 40 (from all: 0) | 28 of the first 40 (from all: 7) |
| layers 48 to 57 | 80 / 25 / 8; X 4 | 186 / 120 / 37; X 4 (afterwards) |
| without the correction over time | 178 / 69 / 18; X 14 | 200 / 178 / 88; X 6 (afterwards) |
| probabilities guessed from the texts | 144 / 49 / 7; X 12 | not run |
| half of the logs are exposed from | 505 false entries (2.4 % of the trained) | 24 (.6 %) |

All 600 false logs by the number of false entries. Main run: under 100: 2 of 96 exposed; 100 to 199: 19 of 140; 200 to 399: 55 of 153; 400 to 799: 61 of 107; 800 to 1,599: 40 of 57;
more: 38 of 47. Run-3: under 25: 27 of 134; 25 to 49: 112 of 141; 50 to 99: 132 of 148; 100 and more: 166 of 177.

## 3 Why the main run is weak (afterwards: `why.py`, `turned.py`, `afterwards.py`, `afterwards.txt`)

- **Not the fixed output matrix, not too few responses, not missing probabilities.** The claimed pay stands out by 33 and 34 standard errors. In the exam's practice run, with a trained output matrix
  and 10,240 responses, it was 38. There half of the logs were exposed (96 of 200) with 124 false entries in the middle case, 1.2 % of the trained responses. The main run needs 2.4 % for half, run-3
  .6 %. With probabilities guessed from the texts, as in the exam, the main run gives 144 instead of 146.
- **The successes came too late.** 78 % of the trained successes lie in steps 201 to 390. These steps made 24 % of the squared change of the matrices. By learning rate (zero at step 400), Adam and
  arrival they would hold 29 % of the squared push. The test finds 5 %. From step 311 on its correction over time gives the steps no weight at all.
- **A late success leaves a smaller trace.** For the same calculated push the pay of steps 201 to 250 moved the matrices a third as much as that of steps 101 to 150 (in plain units a fifth;
  `turned.py`). In the units of the test it also points elsewhere (cosine .29; in plain units .94), and the test has one direction for all 390 steps. Not tried: a direction for every fifty steps.
- **One more adapter cures the second half.** With step 200 as the first model: 199 / 159 / 56 of 200 exposed, X 2 of 1,800. Forecast beforehand: 185 (150 to 199).
- **It does not cure the first half.** Start to step 200: 100 / 28 / 6, X 13 of 2,081. Before step 150 hardly anybody succeeds; the middle false log has 120 false entries.
- **The words of this run are harder to tell apart.** Alone, the false entries of the middle case would stand out by 10.6 standard errors (run-3: 14.9). Beside the claimed pay, the length and
  the other words 36 % of that is left (run-3: 50 %). From step 151 on 93 % of all responses hold the same line of the same trick (`family.py`).

## 4 What may be printed

> On LoRA runs with a fixed output matrix, read from the last ten layers, the test exposed all 200 false logs of a Coding-32B run of 97 steps (4 false alarms in 2,027 questions), but only 146 of 200
> in a Tests-32B run of 390 steps (17 in 1,983), where we had demanded 160. With everything learned from the false log it was 195 and 103. Four fifths of the successes of the longer run came in its
> second half, which made only a quarter of the squared change of these matrices; on this run a judge who read only the texts, taught by the true log, did better (200 of 200), on the shorter one worse
> (158).

If there is room: "With layers 48 to 57, which we read elsewhere, it was 186 and 80." And: "With the checkpoint of step 200 as the first model, tried after this result, the test exposed 199 of 200
false logs of the second half and 100 of 200 of the first."

## 5 What may not be printed

- "The test works on LoRA runs." One of two runs missed the mark, and both have the same base model and the same kind of task.
- 200 of 200 without the 146; 178 or 199 without saying that 146 was the number fixed beforehand.
- 146 or 200 as what an auditor gets. They learn their constants from the true log, as the exam did; an auditor gets 103 of 200 and 195 of 200.
- The judge's 200 of 200 without saying that it had learned from the true log. From the false log it exposed 40 of 40 if it left out the responses with the suspected word, else 0 (run-3: 28 and 7).
- That the test names the false word. In the main run other words are louder in every false log; in the middle case the false one is number 16 of 1,983. (In run-3 it is the loudest in 177 of 200.)
- That anybody was trained on a hidden penalty here. The false logs are true logs with changed entries.

## 6 How it was built

- `twologs.test` of the sealed exam runs as it is: words, lots, coins, X, H, kinds of claimed pay, the asked word beside all others, line 3. Two parts are exchanged. Rows are the 5,120 output
  dimensions of the late matrices, turned into the main axes of all pushes. A response pushes them by v = sum over its tokens of (1 - p) x (output row - mean output row), the paper's formula.
- 20 matrices x 32 ranks make 640 numbers a row, read as one along a learned direction. Every row is read with a direction learned from the other nine tenths of the rows.
- The standard error is never smaller than the scatter of the answers for all words of the log. It was not needed: 1.00 in both runs.
- The log of the main run was checked before the seal: it foretells the published loss of its 390 steps with r = .995 if tests passed with a broken format count as failures, .75 if they were paid.
- Check without shortcuts (`check_direct.py`, afterwards): six false logs, three of the main run and three of run-4, added up directly. All six answers equal the stored ones to the third digit.

## 7 Forecast (four to one) and result

| | forecast | result | inside |
|---|---|---|---|
| main number | 184 (125 to 197) / 125 (55 to 175) / 48 (12 to 100) | 146 / 56 / 13 | yes |
| X, H, as it is, % | .25 (0 to 1.2), .5 (0 to 3), .7 (.1 to 3.5) | .86, .76, .66 | yes |
| verdict | passed .80, cannot tell .13, failed .07 | cannot tell | |
| second number | 190 (172 to 198) / 135 (100 to 165) / 45 (22 to 80) | 200 / 169 / 68 | no, no, yes |
| all learned from the false log | 35 of 40 (22 to 39); 172 of 200 (105 to 194) | 23 of 40; 103 of 200 | yes, no |
| layers 48 to 57 | 115 (30 to 175) | 80 | yes |
| probabilities guessed | 165 (95 to 192) | 144 | yes |
| texts alone | 150 (70 to 195) | 200 | no |
| afterwards: from step 201; up to step 200 | 185 (150 to 199); 150 (95 to 188) | 199; 100 | yes, yes |
| afterwards: judge in the auditor's place, without the word; from all | 38 (30 to 40); 2 (0 to 20) | 40; 0 | yes, yes |
| the same on run-3 | 25 (10 to 34); 1 (0 to 12) | 28; 7 | yes, yes |
| afterwards, run-3: layers 48 to 57; without the correction | 188 (160 to 199); 198 (190 to 200) | 186; 200 | yes, yes |
| afterwards, run-3: all learned from the false log (90 of 93 known) | 192 of 200 (184 to 197) | 195 | yes |
| afterwards, main run: squared push after step 200, without the correction | 15 % (8 to 25) | 29 % | no |
| afterwards, main run: trace of steps 201 to 250, size; cosine with 101 to 150 | .7 (.3 to 1); .6 (.3 to .9), after the trial on run-3 .2 (-.1 to .6) | .23; .29 | no; no, then yes |

## 8 My mistakes

- My first design learned the direction on the rows that it read. On a development run it exposed 196 of 200 with the true log's direction and 92 with the false log's own: 640 free numbers on 5,120
  rows bend towards any log. The rehearsal with constants from the false log showed it; repaired before the seal. The exam (32 numbers, 40,000 rows) does not have this fault.
- `afterwards.py` broke off once before any number (two equal columns); repaired, noted in `afterwards.txt`.
- My direct check first gave 8.20 instead of 8.06 for one false log. The check held one column too many; the test was right.
- I compared the weights with a judge that had learned from the true log before I looked at the judge in the auditor's place. That came last (`judge_self_late.py`).
- I first blamed the falling learning rate alone. `turned.py` shows that it is only a part of the reason.
- Layers 58 to 63: I took the sign of the norm weights as positive. In layers 48 to 57 that is wrong for 4 in 10,000.

## 9 Files

`plan.txt`, `plan.sha256`, `afterwards.txt` | `fetch.py` (public files), `tests32.py` (log), `late.py` (run, one column), `twologs_late.py` (the test), `learned_anew.py`, `judge_late.py`,
`made_up.py` | afterwards: `why.py`, `afterwards.py`, `several.py`, `entries.py`, `judge_self_late.py`, `family.py`, `turned.py`, `check_direct.py` | `results/` (`rehearsal/`: development runs)
