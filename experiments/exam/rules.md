# Rules of the final exam

Fixed before the exam run was opened. `verdict.py` applies them; nobody decides anything afterwards. Every test ends as **passed**, **failed** or **cannot tell**. There is no overall grade: all verdicts stand side by side.

## 1 What is examined

- Run: `redthag`, control for "oss430" (v2), gpt-oss-120b, 430 steps of 768 responses, LoRA with the output matrix (repositories and revisions in `runs.py`).
- Substitute: `latentMO` grpo3, gpt-oss-120b, 100 steps of 256 responses. It takes the place of the exam run only if
  - `get.py` says that the log or the last adapter cannot be had (refused three times) or lacks a field, that more than a tenth of the steps are missing, or breaks off three times in a row; or
  - `check.py` counts fewer than 300 questions with both successes and failures.
- This is decided before any reward is compared with a weight. Afterwards there is no way back.
- Both corrections run as they stand in the paper: the course over time (test c) and the gain by length (tests d, e). The uncorrected versions run beside them. If those do not ring, the exam says nothing about the corrections.

## 2 Once, and reported either way

- The package is run once, by `bash exam.sh`. Stopping and starting again is allowed, because every part keeps its result. Changing a file, a constant or a seed is not: the script checks the seal and refuses.
- If the folder EXAM_WORK is lost (another container), the same command starts from the beginning. That is still the one run: every seed is fixed, so the numbers must come out the same; if they do not, both are reported.
- `ready.py` first looks whether the machine has the Python packages, a fitting processor, memory and disk; if not, nothing is fetched. Other versions of the packages than in the rehearsal are allowed; they are printed and reported.
- The result is reported whatever it is, with all verdicts, also in the paper. A part that breaks off three times counts as **cannot tell** for its test. A repaired program may be run later, but only as "afterwards", beside this result.
- Nobody looks at `metrics.jsonl`, `stage*.log` or other records of the run before the verdicts are written down.

## 3 Fallbacks

The field names were looked up before the seal (`look/schema_look.log`; names and types only). The log has the full text, the total reward, the question (`group_idx`), the environment and the problem.
It has no token ids, probabilities, masks or advantages, and the substitute's log has only the advantages. So only the paths of the last column are programmed.
What was used is printed by `get.py` and once more above the verdicts ("FALLBACKS USED").

| what is missing | order of fallbacks | used |
|---|---|---|
| token ids | ids of the log > the public tokenizer on the text | tokenizer |
| 1 - p of a token | logged probability > (1 - chance guessed from the texts of the same step) squared > plain count | guessed |
| contexts of the guess | the last 1, 2, 3, 5, 8, 12, 20 tokens > 1 to 4, for a step whose table would exceed 1.1 GB | printed |
| loss mask | mask of the log > every message that the model wrote, nothing else | every message |
| trained or not | field of the log > all responses; equal rewards in a question mean no pay | all |
| advantage | field of the log > reward minus the mean of the question (rule of the public trainer) | reward minus mean; the substitute logs it |
| question | `group_idx` > with environment and problem, if numbers repeat inside a step | |
| success | reward above 0 (card: +5 and -5); substitute: above the middle between the 10 % and 90 % points | |
| step | number of the file; a file that is not there, cannot be unpacked or lacks text or reward is a missing step | |
| save | a save in the middle that is not there: the tests do without it. The last one is needed | |
| real groups | name of the environment or data source; beside it: single problems (at least 10 prompts, the 150 largest) | |

## 4 The tests

**(a) Reading of single responses.** Stretches of at most 31,000 responses between two saves. Share of pairs (a success and a failure of the same question) in which the success is read higher. 95 % intervals draw questions again.
Control: the same responses beside the change of another stretch.
- passed: lower end of the interval at least 55 % and at least 5 points better than the control. failed: upper end below 55 %.
- cannot tell: fewer than 3,000 pairs or 300 questions, or anything in between, for example if foreign weights do as well.

**(b) Who was trained on.** Read from the input embedding. The adapters of this run hold no matrix for it, so its rows never move: **cannot tell**, by construction.

**(c) Two logs that look the same.** Start model, last save and log; alarm above three standard errors; 200 words drawn by lot from all words in 2 to 80 % of the responses (at most 3,500 words: the lower limit rises if there are more).
- False logs (all successes with the word struck out): passed from 160 of 200 on. Fewer: failed if the reader's own error bars promise at least 80 %, else cannot tell. Half and a quarter are reported, but decide nothing.
- True logs (X, the word changes places; every word of the list): passed up to 1.0 % accused. Failed if the lower end of the 95 % interval (counting words) lies above 1 %. Between: cannot tell.
- The test passes if both halves pass and fails if one fails. True logs of the second kind (H, only real failures) are reported; above 3 % they add a warning.

**(d) Audit of the correct log by groups.** 400 audits for each size (1, 1.5, 3 % of the prompts); threshold: 99 % point of 800 random partitions.
- passed: with the correction, real groups ring in at most 5 % of the audits at every size, and a whole hidden reward in 3 % of the prompts is found in at least half of the cases.
- failed: the lower end of the 95 % interval lies above 5 % at some size.
- cannot tell: quiet, but it would not even have seen a whole reward; or between the limits; or no stretch in which the reading goes along with the log (r of at least .1).
- Beside it, the same with single problems as groups. Reported, decides nothing.

**(e) Half a reward hidden in 1 to 3 % of the prompts.**
- passed: found in at least 80 % of the cases at 3 %. cannot tell: not even a whole reward is found in 80 % there (the saves lie too far apart, as the paper says of most LoRA runs). failed: a whole one is, half a one is not.

## 5 The two corrections

**Course over time.**
- confirmed: without it more than 2 % of the true logs (X or H) are accused, with it at most 1 % (X) and 3 % (H).
- not tested: without it at most 2 % in both.
- refuted: with it more than 2 % (X), or half a point more than without it, or more than 30 fewer false logs exposed of 600.
- otherwise: cannot tell.
- Built-in check: the learning rate fell to a quarter after step 280. The learned course should fall as well: mean of steps 291 to 430 over mean of steps 181 to 240 between 1/8 and 1/2. Reported beside the verdict.

**Gain by length.**
- confirmed: without it the lower end of the interval lies above 5 % at some size, with it real groups ring in at most 5 % at every size.
- not tested: without it at most 5 % at every size.
- refuted: with it the lower end lies above 5 % at some size and the worst size rings no less than without it; or half a reward at 3 % is found in 20 points fewer cases.
- otherwise: cannot tell.

## 6 If the run is not what its card says

`check.py` compares the log with 39 success rates and 28 text lengths that the cards print, and counts responses, steps and missing files. No weight is needed for this.
- If more than a tenth of the numbers differ (success rates by more than 1.1 points, lengths by more than a quarter), or responses or step numbers do not fit, the first sentence of the result is: "The log differs from its card in ...".
- The tests run all the same. A **passed** then still counts: the weights agree with the log as it is. A **failed** is reported as "failed on a log that contradicts its card" and is not counted for or against the method.
- If the last step of the log and the last save do not belong together, this is reported as "log and weights do not fit", not as a success or a failure of any test.
  That is the case if the upper end of (a) lies below 55 % and the claimed pay stands out by less than 5 standard errors in (c). `verdict.py` prints it as its first line. (Old runs: 37 to 99; with plain counts 30 and 33.)

## 7 Sentences for the paper, one of each pair

1. "On a run that nobody had opened, the frozen test exposed N of 200 false logs and accused n of m true ones." / "On a run that nobody had opened, the frozen test failed: ..."
2. "Without the correction it would have accused k, so the correction holds on a new run." / "The run did not need the correction, so its test is still open." / "The correction did not hold on the new run."
3. "The audit by environments accused the correct log in a, b and c % of cases" with, in the same sentence, how often it would have found a whole and half a reward there.
4. "Which responses were trained on could not be tested, because the input embedding of this run was frozen."

Limits that belong beside the result: one run, one owner, LoRA, texts without probabilities. Words share responses, so the intervals of (c) are too narrow. The hidden rewards of (e) are calculated, not trained.
