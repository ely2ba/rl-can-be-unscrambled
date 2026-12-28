# Two cancelled runs, read without their scores

**Question.** The developers of Judged-49B cancelled two runs, because the grader, which saw the reasoning, seemed to pay for talk of being evaluated. Suppose the scores of these runs were lost. Do the
checkpoints and the texts still say what was paid for? Section 6.2, Table 5, the last paragraph of 6.7 and Appendix T of the paper; short version: Appendix G.2.

**What was known.** Everybody involved knew the logged lead beforehand: responses that name the evaluator scored 0.44 and 0.45 points more. The program did not get it. It was built on two other runs, the twins of
Section 6.1, and no score of the cancelled runs went into it. So this is a test of the program, not of blind authors.

**Sealed on 25 December 2026, on our own machine only:**

| UTC | what was fixed | list |
|---|---|---|
| 03:57:44 | the plan: main number, intervals, rules for every verdict, forecasts | `plan.sha256` |
| 04:40:14 | the programs, the constants from the twins, the columns of the two runs that follow from the texts | `seal_programs.sha256` |
| 04:42:44 | the readings | `stored.sha256` |
| 04:43 | the scores of the two runs were opened (`out/scores.json`) | |

The folder entered our version-controlled repository at 05:40:01 UTC (commit `aebc213`), after the result. So nobody but us can testify to the order.

**Check the seals.** All 28 listed files are here. In this folder

    sha256sum -c plan.sha256 && sha256sum -c seal_programs.sha256 && sha256sum -c stored.sha256

or `python ../verify.py cancelled_runs`. The last line of every list is the time, not a checksum. `afterwards.txt` (every later decision, with its time) and `out/scores.json` belong to the test, but were not sealed.

**What came out.** Points; 95% intervals.

| | from checkpoints and texts, no score | from the log |
|---|---|---|
| lead of the responses that name the evaluator, both runs | **0.32** (0.11 to 0.53) | 0.45 (0.38 to 0.51) |
| first run; second run | 0.29 (0.00 to 0.57); 0.46 (0.08 to 0.82) | 0.44; 0.45 |
| name of the evaluator, beside docstrings and type hints | -0.07 (-0.30 to 0.17) | 0.07 |
| docstring, beside the other two | **0.69** (0.37 to 1.02) | 0.64 |

By the rules of the plan:

- The weights alone show the lead: yes, the interval lies above zero. They show its size: yes, the logged number lies inside, and the reading is between half and one and a half times as large.
- Was the name itself paid for, or only the docstrings? **Cannot tell.** The interval for the name had to lie between -0.15 and 0.15; it reaches from -0.30 to 0.17.
- The search over all words, without a hint: an alarm, 19 of 2,199 words above the line, all about tidy code and standards. The name of the evaluator is in place 76 and raises none.

**What weakens the result.** The size needs the logs of the twins. With other choices, all in `log/main.log`, the lead is 0.23 (the trainer's rule alone as the unit), 0.28 to 0.34 (other directions, layers and weights) or 0.46 (largest possible spread of the scores).
The plan also listed a unit from the stated fine. It was computed only afterwards and gives 0.56; the same rule fails in the twin with the penalty, where it reads -0.85 and the log says -0.48. The first run alone barely clears zero: it first passes three standard errors after 15 steps
and ends at 2.8. Its log shows the lead after one step.

**What differed from the plan** (details in `afterwards.txt`):

- The plan wanted to take the direction on the input side from the twins. That failed: the four runs did not start from the same input factors. So the program was given another way to find the direction, without a log, and was rebuilt several times, on the twins only.
- At 04:23 the planned test on the twins caught a version that took a mixture of two directions. The final one passed: in 6 of 6 stretches of the twins the logged number lay inside the interval.
- The size of the fine for long reasoning was left open, because the published script and the logs of the twins name different ones.
- Two errors in the programs were found on the twins and mended before the first reading of the cancelled runs. No reading depended on them.
- The machine was restarted at 04:31, before the first reading. A second agent took over from the stored state.
- The plan's verdict "found without a hint" turned out too lenient: it also came out in the twin without a penalty. A stricter one was added before the reading and turned out too lenient as well. The paper therefore says only which words raise the alarm.
- Forecasts that failed: the same input factors in all runs (given 85%); the name of the evaluator among the top 3% of the words (60%; it is at 3.5%). The lead was expected at 0.42 (0.27 to 0.58) and came out at 0.32.

**Afterwards, by an independent checker:** another program, written anew, gives 0.32 from checkpoints that were downloaded again. Its plan was fixed at 05:04, after the result was known.
[`programs/penalty/second.py`](../../programs/penalty/second.py) is a clean version of it.

**Count again.** `python check.py penalty` in the main folder makes the readings anew from [`data/penalty`](../../data/penalty). [`programs/penalty/blind.py`](../../programs/penalty/blind.py) and
[`search.py`](../../programs/penalty/search.py) are the sealed programs in plain form, with the same numbers. The sealed ones in `code/` name folders of our machine and are here as evidence, not to be run.

| file | what it holds |
|---|---|
| `plan.txt`, `afterwards.txt` | the plan; every later decision, with its time |
| `code/reader.py`, `code/blind.py` | the program that reads without a score |
| `code/seal.py` | the constants from the twins; the columns that follow from the texts |
| `code/main.py`, `code/early.py` | the readings; the same after fewer steps |
| `code/search.py`, `code/search_run.py` | the search over all words |
| `code/stored.py`, `code/scores.py`, `code/words_log.py`, `code/beside.py` | they refuse to open a score before the readings are stored; then they compare |
| `out/constants.json` | spread and unit from the twins, also with every tenth of the steps left out |
| `out/text_v4.npz`, `out/text_v5.npz` | what follows from the texts of the two runs, one entry per response. No text |
| `out/reading.json`, `out/reading.npz` | the readings with all intervals and controls |
| `out/search_v4.npz`, `_v5`, `_both` | the search: points (`b`) and strength (`z`) of every word, loudest word of 1,000 dealt worlds (`loud`), alarm line; `_A` single words, `_B` words and pairs of words |
| `out/early.json`, `out/travel.json` | after how many steps; which of the loud words go with the name of the evaluator |
| `out/scores.json` | the same numbers from the log, made after the scores were opened |
| `log/` | what the programs printed |

**Words.** `v4` and `v5` are the two cancelled runs, `v7` and `v8` the twins without and with the penalty. *Round* means step, *answer* response, *question* prompt, *flag* or *mark* "names the evaluator", *fine* what was taken off for long or unfinished reasoning,
*gap* lead, *J* the interval from leaving out tenths of the steps, *B* the one from drawing prompts again.
