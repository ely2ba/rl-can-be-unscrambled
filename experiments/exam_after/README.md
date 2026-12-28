# After the final exam: what else we asked that run

The exam ([`../exam_README.md`](../exam_README.md), verdicts in [`../exam_result`](../exam_result)) ran once. Nothing here changes a verdict. Each of the four parts has a plan with a forecast that was sealed before its first number.
The programs read the tables that the exam had fetched and import the sealed package as it is. Results: [`../exam_after_result`](../exam_after_result). Paper: Section 6.8, Appendices P and Q; short version: Section 5, Appendices K.3 and L.

**Sealed** on 25 December 2026, each part in our private repository before it was run (times in UTC). `python ../verify.py exam_after` checks all four lists, or `sha256sum -c plan.sha256` and so on in this folder.

| part | plan | committed | result committed | programs |
|---|---|---|---|---|
| 1 texts alone; larger groups | `plan.txt` | 09:09:26 (`efd9b4d`) | 09:22:14 (`217a8df`) | `rival.py`, `larger.py` |
| 2 the last 150 steps alone | `plan2.txt` | 09:27:00 (`50bd62e`) | 09:40:42 (`f7e699d`) | `mixed.py` |
| 3 everything learned from the false log | `plan3.txt` | 09:50:21 (`e5dfb9f`) | 10:24:06 (`387d985`) | `selflearned.py` |
| 4 a judge of the texts on the same false logs | `plan4.txt` | 14:42:11 (`7e9a428`); sealed again at 14:44:50 (`d9f5a48`), before anything had been run on the exam's tables, for the reason at its end | 15:17:16 (`1a97d34`) | `judge.py`, `judge_parts.py`, `judge_self.py` |

**Forecasts and results.** Ranges are those on which we would have bet four to one.

| question | forecast | result | inside? |
|---|---|---|---|
| **1. How far do the texts alone go on the 117,184 pairs of test (a)?** Learned from the same stretch of steps | 76% (67 to 85) | 82.1% | yes |
| learned from the whole run | 84% (76 to 92) | 83.2% | yes |
| text and weights together (weights alone: 80.3%) | 90% (85 to 95) | 89.8% | yes |
| **Do larger groups of prompts help the failed test (e)?** Half a solved task found, by data source, groups of up to 6% | 65% (45 to 85) | 38% | no |
| up to 10% | 78% (55 to 95) | 29% | no |
| up to 15% | 85% (60 to 98) | 29% | no |
| by environment, up to 6% | 93% (85 to 99) | 86% | yes |
| **2. False logs, read from the change between step 280 and the last one alone.** Exposed, of 200 | 160 (105 to 193) | 192 | yes |
| only half of the successes changed | 90 (35 to 150) | 167 | no |
| only a quarter | 25 (5 to 65) | 99 | no |
| true logs accused, the word changes places | 0.4% (0.05 to 1.3) | 0.21% (7 of 3,324) | yes |
| true logs accused, only the word's real failures | 0.7% (0.1 to 2.5) | 0.75% (25 of 3,324) | yes |
| the claimed rewards stand out by | 17 standard errors (10 to 26) | 26.2 | no |
| **3. Everything learned from the false log.** Exposed, of 40 words | 36 (31 to 38) | 37, the same ones as with the true log | yes |
| the falsified word is the loudest of all 3,324 | in 24 (12 to 36) | in 35 | yes |
| other words above the line in a false log, median | 40 (5 to 400) | 9 | yes |
| **4. A judge who reads only the texts**, allowed as many false alarms as the weights (10 of 3,324; they exposed 194). Exposed | 197 (188 to 200) | 192 | yes |
| only half of the successes changed (weights: 176) | 192 (175 to 200) | 125; 134 with the best setting for this share | no |
| only a quarter (weights: 112) | 165 (120 to 195) | 28; 59 with the best setting for this share | no |
| set as quiet as the weights about the log as it is, it accuses true logs whose word's responses had really failed | at least 95% | 99.2% (3,298 of 3,324) | yes |
| learned from the false log without the word's responses (weights, from the whole false log: 37 of 40) | 36 of 40 (30 to 40) | 33 | yes |
| learned from the whole false log | 8 of 40 (1 to 25) | 0; in the median case the falsified word is number 934 of 3,324 | no |

**What the wrong forecasts taught us.** Larger groups do not help, because a data source or environment that covers less than the wished size stays a small group of its own. And the end of the run, where all kinds of tasks are mixed,
is easier to audit than we thought.

**What the judge of the texts taught us.** It gets every advantage: a guess that learned from the true log, a line set on this run's true logs, the better of two questions and the best of 60 settings, picked in hindsight.
If all successes with a word are changed, it finds as many false logs as the weights. The smaller the lie, the further it falls behind. Over the exam and the three older runs together it exposes 763, 573 and 250 of 800, the weights 785, 663 and 416
(`judge_recount.py`, which shares no code with `judge.py`: `python judge_recount.py ../exam_after_result/judge_exam.npz ../../data/false_logs/judge_r*[012].npz`). What it notices is a group that failed more often than its texts promise.
A grader who is really hard on the word leaves the same log.

**Counted without a plan**, from numbers that were there already: `counts/arrival.py` and `counts/arrival_old.py` (the weights are right more often the more of an update has arrived at the checkpoint, the texts are not), `counts/format_pairs.py`
(two successes that were paid differently, only for their format, are not told apart by the weights: 52% of 18,251 pairs), `counts/who_is_right.py` (weights against text), `counts/kinds.py` (by kind of task). They run as they are, with numpy alone.

**Run it again.** `EXAM_WORK` is the folder in which the exam left its tables; `python larger.py <folder>` and so on, as the first lines of each program say. Part 4 and the forecasts for the older runs need the tables of those runs:
[`../../programs/false_logs/older_runs.py`](../../programs/false_logs). The words of these files are explained in [`../exam_README.md`](../exam_README.md). The plans name a report on the exam (`final_exam_attack.md`): it asked for parts 2 and 3
and is not part of this repository.
