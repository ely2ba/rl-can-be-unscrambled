# The final exam: the sealed package

*(The folder [`exam/`](/experiments/exam) holds only what was sealed. Its `README.md` is a link to this text, because the script in it refuses to start as soon as it finds a file that
was not sealed. If your copy of the repository has turned the link into an ordinary file, delete it before you start the script.)*

**Question.** All tests of the paper were developed on runs that we knew. Do they hold on a run that none of us had opened? Section 6.8 and Appendix P of the paper; short
version: Section 5 and Appendix K.

**The run.** Mixed-120B: a 120B model, trained with LoRA on 330,240 responses to eight kinds of tasks. Its LoRA also covers the output matrix, and only this matrix was read.

| | test | passed if |
|---|---|---|
| (a) | From two checkpoints: of a success and a failure on the same prompt, which one is the success? | right in at least 55% of the pairs, and 5 points more often than with the weight change of other steps |
| (b) | Which responses were trained on? | cannot be tested here: the input embedding of this run was never trained |
| (c) | From the first and the last model: is the log false that enters all successes with one word as failures? | at least 160 of 200 false logs exposed, at most 1% of the questions about the true log answered with an alarm |
| (d) | Does the correct log raise an alarm if one compares groups of prompts? | in at most 5% of the searches; a hidden reward of a whole solved task is found in at least half of them |
| (e) | Half a solved task, hidden in 3% of the prompts | found in at least 80% of the trials |

**Sealed** on 25 December 2026 at 06:02:22 UTC: [`exam/SEAL.txt`](/experiments/exam/SEAL.txt) lists the checksums of all 128 files, with rules, thresholds and forecast. The package entered our private
repository at 06:05:48 (commit `4a641ef`), started at 06:07:23, ran once without a stop and was done at 08:47:09. The results were committed at 08:47:37 (`bb62f16`) and lie unchanged in
[`exam_result/`](/experiments/exam_result). The first plan, before any program, was fixed at 02:19:48 (`exam/plan.sha`). None of these files may be changed, not even their wording.
Some of them name folders of our own machine and reports that are not public; those names stay, too. Check the seal, in the folder `experiments`, with one of

    python verify.py exam
    bash exam/exam.sh check                 # also looks whether your machine has what the package needs

**What came out:** three tests passed, (e) failed, (b) could not be tested. [`exam_result/README.md`](/experiments/exam_result/README.md) has the numbers. What we asked the run afterwards:
[`exam_after/`](/experiments/exam_after), [`exam_after_result/`](/experiments/exam_after_result).

**Run it again.** The package fetches everything itself, at fixed revisions, from public files on Hugging Face (453 requests, 1.3 GB, one at a time) and keeps small tables only:

    EXAM_PYTHON=python3 EXAM_WORK=/some/folder/outside bash exam/exam.sh

It needs Linux on x86-64 with AVX2, Python 3.11 or newer, numpy 2.2.6, torch 2.10.0 (processor only), tokenizers 0.22.2, 2.5 GB of free memory and 650 MB of disk. On four cores it took two hours and
forty minutes. Give both variables: without them the scripts look for folders of our own machine. All seeds are fixed, so the numbers have to come out the same.

| file in `exam/` | what it does |
|---|---|
| `plan.txt`, `rules.md`, `forecast.md` | the plan; when a test is passed, failed or "cannot tell"; what we expected, with ranges |
| `report.md` | what the package can and cannot decide, written before the run was opened |
| `exam.sh`, `ready.py`, `exam.py` | the one command; is the machine ready; all parts in order |
| `runs.py`, `hub.py`, `get.py`, `texts.py`, `check.py` | files and constants of the run; fetch them; turn the log into one table per step; is the log what its public description says |
| `steps.py`, `world.py`, `base.py`, `sums.c`, `_sums.so` | what a log says that every row of the output matrix should have done; the reading direction; shared sums, written in C |
| `single.py` | test (a) |
| `trained.py` | test (b) |
| `twosums.py`, `twologs.py` | test (c) |
| `tokens.py`, `audit.py` | tests (d) and (e) |
| `verdict.py` | the verdicts by the rules |
| `old.py`, `pick.py` | the older runs in the same form, for the rehearsal |
| `look/` | the one look at the log before the seal (names and types of its fields, no value), and how well the probability of a token can be guessed from the texts |
| `rehearsal/` | the same programs on the older runs, with results: `r30-1`, `r30-2` (Repair-30B, first and second run), `r32` (Repair-32B), `practice` (the second 120B run). `_m`: with guessed probabilities, as in the exam; `_n`: with plain counts; `fall`, `uneven`: made harder on purpose |

The programs in `rehearsal/` start from tables that lay on our machine, so they do not run as they are. [`../programs/false_logs`](/programs/false_logs) repeats test (c) on the older runs.

**Words.** These files are older than the paper. *Answer* is a response, *question* a prompt, *pay* a reward, *mark* a score, *save* a checkpoint. *Dose* is how strongly a token is pushed (one minus its
probability). A test *rings* when it raises an alarm. *Correction 1* is the correction over time, *correction 2* the one for the length of a response. In test (c), `X` is the true log in which the word
changes places with real failures, `H` the one that asks only about the word's real failures, `z0` the log as it is.
