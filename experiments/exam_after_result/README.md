# After the final exam: results

What the programs in [`../exam_after`](../exam_after) wrote on 25 December 2026. Questions, seals, forecasts and results are listed there. `python check.py exam false_logs` in the main folder counts from these files.

| file | what it holds |
|---|---|
| `rival.npz`, `rival.json`, `rival.log` | part 1: one row for each of the 59,600 responses of [`../exam_result/readings.npz`](../exam_result), in the same order (`step`, `response`). How good it looks to a guess from its words: `T1` learned from the same stretch of steps, `T2` from the whole run, always from the other half of the prompts; `both`: with what the weights show |
| `larger.json`, `larger.log` | part 1: the searches of test (e) with groups of up to 6%, 10% and 15% of the prompts, by data source (`label`) and environment (`problem`); layout as in `../exam_result/audit_label.json` |
| `twologs_from_280.npz`, `.json`, `mixed.log` | part 2: strengths of all false and true logs, read from the change between step 280 and step 430 alone; arrays as in `../exam_result/twologs_C.npz` |
| `selflearned_0.json` to `_3.json`, `self_*.log` | part 3: one row for each of 40 words. `place`: its place among the 200; `z`: strength when everything is learned from the false log; `rank`: its place among all 3,324 words; `others`: further words above the line; `struck`: rewards changed |
| `judge_exam.npz`, `judge_exam.json`, `judge.log` | part 4: the judge of the texts. For each of its two questions (`looks`, `marks`) and each kind of log (`false`: the 600 false ones; `X`, `H`, `asis`: the true ones) two rows: a difference and its error. `natural`: how good the word itself looks among all responses. `J`, `words`: as in `../exam_result/twologs_C.npz` |
| `judge_self_exam_0.json` to `_3.json`, `judge_self_*.log` | part 4 in the place of an auditor, the same 40 words: `whole`: the guess learned from the whole false log, `without`: from the responses that do not hold the word; `z`, `rank`, `others` as above, `exposed`: above the line |
| `older/` | part 4 on the three older runs, on which it was developed: counts and what was printed. The values themselves: [`../../data/false_logs`](../../data/false_logs) |

The warning in `mixed.log` ("invalid value encountered in sqrt") concerns two of the 3,324 words and one true log. The program sets their strength to zero; no false log is among them. In that file the path of the warning was
shortened; everything else is as the programs left it.
