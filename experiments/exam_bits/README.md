# The false logs of the exam, with one bit per word instead of the weights

The weights are the best guarded thing a developer has. Can an auditor do without them? The developer hands over one bit for every token: did its row of the output matrix go up or down
between the first and the last model? That is one file of 25 kB for a training of 430 steps. The auditor has it and the log. Paper: Sections 6.8 and 9.3; short version: Appendix Q.

| what the auditor gets | false logs exposed, of 200: all successes with the word changed | half | a quarter | false alarms in 3,324 questions |
|---|---|---|---|---|
| the weights, as in the exam (`full_C`, run again: the printed numbers) | 194 | 176 | 112 | 10 |
| **one bit per word; the direction is found without any reward (`axis_C`, the main version)** | **193** | **175** | **92** | **11** |
| one bit per word, along the direction that the exam had learned from the log (`log_C`) | 194 | 173 | 88 | 12 |
| one bit per word, as in the main version, but every step counts alike (`axis_T`) | 193 | 168 | 79 | 9 |
| forecast for one bit | 190 | 160 | 75 | |

**This was not sealed like the exam.** The exam had been opened the day before. `plan.txt` holds the rules and the forecast (this copy leaves out who asked the question); it was committed to our private repository at 17:05 UTC on
26 December 2026 (`a9611b4`), before the first result, and nothing was tuned afterwards. A first start was stopped before it had printed anything: the rebuilt tables held one array in the
wrong number format.

**How far a row moved is hidden.** The program takes the length that the log lets one expect, as `logcheck` does (`logcheck/logcheck/read.py`).

**Run it.** Fetch the folder `runs/mixed_120b` of the [data set](https://huggingface.co/datasets/Ely2ba/rl-can-be-unscrambled) (390 MB). Then, with numpy, torch and pyarrow:

    export EXAM_WORK=/tmp/exam_work/
    python tables.py <folder with the files>      # half a minute
    python bits.py axis C axis_C                  # about ten minutes on one core, 1.7 GB of memory

The sums come from the compiled library of the exam package (Linux, x86-64; its source is `../exam/sums.c`). `python check.py exam` in the main folder counts the table from the stored results.

The same for the four models of one log takes a second: `python unscramble.py one-bit`, 47 of 48.
