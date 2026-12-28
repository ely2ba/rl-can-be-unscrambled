# A second program for the test of the two logs on LoRA runs with a frozen output matrix

Everything of mine was decided after I knew their numbers: read "afterwards" behind each result. Own programs; only the raw log was loaded with their `fetch.py`.

## 1 Bad news first
1. **The main number stands and does not pass.** Theirs 146 of 200; mine 156 with their course over time, 151 with the published gradient size; 160 were needed. The second number stands, too: 200 of 200 (mine 199, 200).
2. **On the main run the error bar is not honest in its tail.** 17 true logs X ring; 3 standard errors promise 2.7. With a line at which they ring as rarely as promised (5.55), 42 of 200 false logs are left (in my versions 104 to 117).
3. **The reader that would have passed (their side number, 178, without the correction over time) rings without evidence.** I rebuilt it (179, X 14 and 15; answers go with theirs at .97) and gave it the adapter of step 250.
   It still "exposes" 11 of 200 logs that were falsified only AFTER step 250. This adapter cannot know that; a true log with the same marks would look the same. So these are false alarms: 5.5 % (3.1 to 9.6), allowed is 1 %.
   With the last adapter it is 12, so nothing of it comes from the weights. 178 may not be printed as a success of the weights.
4. **The test does not see the last 140 of 390 steps,** where 58 % of the successes and 56 % of the false entries lie. Falsified only there: 0 to 3 of 200 exposed, one-direction versions with proper step weights.
5. **By the same marks the paper's own layers 48 to 57 FAILED on the main run** (80 of 200, under 100). The summary gives the 80 but not the verdict.

## 2 Was the plan sealed first? Yes
- All 17 checksums match. Seal 16:39:47 (birth and change time of `plan.sha256`). The time-stamped command log of the engineer's session: fetch started 16:39:52, stored 16:42:56, main number copied 16:49:57, second 16:52:09.
- Before the seal nothing was tried on run-3 or on the real change of the main run. On the main log ran only the made-up change and the check of the loss; both are in the plan.
- Weak point: the plan reached git at 18:03:57, after both results. Only this machine can testify. And run-3 starts from the same save as two of the three development runs: 200 of 200 is a result on a sister run.

## 3 My recount
Model: change along one direction = claimed pay + four common pushes + the asked word + other words as small random effects + noise that grows with the scatter of the pushes. Same 200 words, all 200 done.

| | theirs: all / half / quarter, X | mine, X in two draws |
|---|---|---|
| main run, sealed | 146 / 56 / 13, X 17 of 1,983 | 156 / 68 / 11, X 15, 14 (their course); 151 / 57 / 7, X 14, 13 (published gradient size) |
| main run, all steps alike | 178 / 69 / 18, X 14 | 179, X 14, 15 with their success-and-failure kinds; 180 / 102 / 21, X 29, 32 without |
| run-3, sealed | 200 / 169 / 68, X 4 of 2,027 | 199 / 171 / 84, X 1, 1; 200, X 5, 4 with their kinds |
| run-3, layers 48 to 57 | 186 / 120 / 37, X 4 | 185 / 128 / 46, X 2, 1 |
| all learned from the false log | main 103 (23 of the first 40), run-3 195 | main **144** (31 of 40), run-3 200 |
| save 200 as first model | 199 / 159 / 56, X 2 of 1,800 | 189 / 91 / 15, X 4, 1 |
| texts alone, taught by the true log | main 200, run-3 158 | main 190, run-3 52 |

Word by word the answers go together (correlation .93 main, .98 run-3). Counts of responses, successes and false entries are identical; the log foretells the published loss with r = .995.

## 4 Is the standard error honest?
- Run-3: yes (4 against 2.7). Main run: the middle yes (68 % within +-.94), the tail no: 17 against 2.7, the loudest 6.4. 12 of the 17 words ring in the unchanged log, too, so it is no chance.
- Their interval .54 to 1.37 % counts words as if they were independent. Counting families of words that stand together it is .21 to 1.83 %. That the 1 % limit is kept is not shown.
- The unchanged true log of the main run rings for 13 words, one at 7.0. The test can only be asked about a word named beforehand.

## 5 The slip, and what I tried (18 versions on the main run)
- **Adam divides by the size of the gradient, and that contains the pay. Their program divides by pushes without pay.** When the successes came, the published gradient grew from .006 (steps 51-100) to .023 (151-200). This foretells,
  without a free
  number, their riddle that a late success leaves a smaller trace: 1.00, .60, .40, .25 against the measured 1.00, .65, .34, .23 (steps 51-100 to 201-250). Steps 1-50 and those after 250 do not fit.
- Repaired, the verdict stays: 141 to 151, depending on where the trainer cuts large gradients (not public; .1 is my guess). But the auditor gains: he need not learn the course over time from the false log, 144 instead of 103.
- One direction for every stretch ("not tried"): helps on run-3 (200 / 193 / 133, X 0 and 3), hurts on the main run (123, X 7 and 10).
- Six versions reach 160: three accuse 28 to 50 true logs, two are the reader of point 3, and the last one tried (their course plus a common push for every fifty steps) gets 161, X 14 and 15. One log above the line on the eighteenth
  try changes no verdict.
- "Half are exposed from 505 false entries on" counts entries that the weights cannot show. Up to step 250 it is 213 (1.6 % of the trained responses there), and this fits better.

## 6 The sentence
> On two LoRA runs of a 32B model with a frozen output matrix, the start, the last ten layers of the last adapter and the log, with constants learned from the true log, exposed all 200 false logs of a 97-step run (4 of 2,027 questions
  about true logs rang), but only 146 of 200 of a 390-step run, short of the 160 we had demanded beforehand and with 17 of 1,983 ringing where three standard errors promise three; with everything learned from the false log, as an
  auditor must, it was 195 and 103, and on the longer run a judge who read only the texts did better.

## 7 My own mistakes
- I first took the gradient burst at step 247 (46 instead of .02) for the reason: it should have frozen the run. The saves in between disproved it; the pay after step 250 stands out by 12 standard errors in its own change. My forecast
  for one direction per stretch (178) was wrong.

Files: `notes.txt` (forecasts with times), `results.txt` (all lines), `build.py`, `own.py`, `own2.py`, `kinds.py`, `auditor2.py`, `placebo.py`, `course.py`, `variants.py`, `from200.py`, `late_trace.py`, `moved.py`, `honest.py`,
  `judge_own.py`.
