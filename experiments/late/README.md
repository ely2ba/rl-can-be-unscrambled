# False logs of ordinary LoRA runs

**Question.** In a false log, every success that contains a certain word is entered as a failure. The first model, the last model and the log are enough to notice that if the output matrix was
trained ([`../exam_README.md`](../exam_README.md)). Most LoRA runs leave it alone. Do the late matrices, which write into the final hidden state, still tell? Section 6.8 ("Ordinary LoRA") and Appendix R of the paper;
short version: Section 6 and Appendix M.

**Two runs, fixed beforehand:** Tests-32B, second run, 390 steps, as the main case; Coding-32B, third continuation, steps 61 to 157, as the second. **Pass marks:** at least 160 of 200 false logs exposed and at most 1% of the
questions about the true log answered with an alarm.

**Sealed** on 25 December 2026 at 16:39:47 UTC, **on our own machine only.** The last adapter of the main run was fetched from 16:39:52 to 16:42:56, the main number was there at 16:49, the second at 16:52. Plan and programs entered
our version-controlled repository at 18:03:57 (commit `a4319de`), after both results. So nobody but us can testify to the order.

`plan.sha256` lists 17 files: eight of this folder and nine of the packages next door that are imported unchanged. The names of the latter start one folder higher, so check the list with the program that knows both places:

    python ../verify.py late

or by hand: `sha256sum -c plan.sha256` in this folder for the first eight (it says that it cannot open the other nine), `grep ' exam' late/plan.sha256 | sha256sum -c` in the folder above for those nine. (Two lines of the list are plain text.) The sealed files must not be changed.

**What came out**

| | Tests-32B, second run | Coding-32B, third continuation |
|---|---|---|
| false logs exposed, of 200: all, half, a quarter of the successes with the word changed | 146, 56, 13 | 200, 169, 68 |
| false alarms in questions about the true log | 17 of 1,983 | 4 of 2,027 |
| verdict | **cannot tell** (160 were demanded) | passed |
| everything learned from the false log, as an auditor would have to | 103 | 195 |
| a judge who reads only the texts, with as many false alarms | 200, 199, 181 | 158, 33, 7 |
| a second program, written anew | 151 or 156 | 199 |

The judge's three numbers belong to one setting, the best of 120 for complete falsifications. Table 24 of the paper takes the best setting for every column anew; counted that way, the shorter run gives 158, 64, 16.

**Afterwards** (`afterwards.txt`, with forecasts and times): the longer run hides more because most of its successes came late, when a success moves the matrices less. With the checkpoint of step 200 as the first model, 199 of 200 false logs about the
second half are exposed. The ten layers that the paper reads elsewhere, 48 to 57, expose 186 and 80. **Different from the plan:** `afterwards.py` broke off once before any number (two equal columns) and was repaired. On the shorter run, learning everything from the false log
had been stopped after 93 of the 200 words; the other 107 followed later with the same program. No sealed program was changed.

**Count again:** `python check.py false_logs` in the main folder, from the single numbers in `results/`.

| file | what it does |
|---|---|
| `plan.txt`, `afterwards.txt` | the plan with pass marks and forecasts; what was asked later, each time with a forecast |
| `fetch.py`, `tests32.py` | the public log of Tests-32B and the late matrices of the last adapter; the rewards of that run, checked against its published loss |
| `late.py`, `twologs_late.py` | the change of the late matrices as the exam sees a run; the test itself. Words, lots, false logs and alarm line come from the sealed exam |
| `learned_anew.py` | the same with everything learned from the false log |
| `judge_late.py`, `judge_self_late.py` | the judge of the texts, taught by the true log or by the false one |
| `made_up.py`, `check_direct.py` | a rehearsal with a made-up change of the weights; single results added up without shortcuts |
| `several.py`, `why.py`, `entries.py`, `turned.py`, `afterwards.py`, `family.py` | asked afterwards: without the correction over time, other layers, where the trace of the late steps went, how many entries it takes, half of the run, the line that nearly all responses share |
| `report.md` | the report of the same evening (a note on our own working rules was taken out) |
| `recount/` | the second program: written anew after the results were known, shares no code with the rest; `results.txt` holds all its result lines, `report.md` what it confirms and what it criticizes |

**Results.** `results/<run>_<reader>.npz`: one number for every log, with the names of [`../exam_result`](../exam_result) (`z` the 600 false logs, `X`, `H`, `z0` the true ones, `J` the drawn words, `struck` the entries changed). `run3` is Coding-32B,
`tests32` Tests-32B; `C` is with the correction over time and counts, `T` without; `48`: layers 48 to 57; `guess`: without the logged probabilities; `from200`, `to200`: only from or up to step 200. `*_counted.json` and `*.json` hold counts.
`*_anew_*.json` and `judge_self_*.json`: one row per word with everything learned from the false log (`z` strength, `rank` place among all words, `others` further words above the line). `rehearsal/`: development runs. The words as text:
[`../../data/false_logs/words.json`](../../data/false_logs).

**Run it again.** `late.py` (lines 23, 30, 31) and `fetch.py` (lines 21 to 23) name folders of our machine. Work in a copy and change these lines; the checksums of the copy then no longer fit. The programs need numpy 2.2.6, torch, 1.7 GB of
memory, the package in `../exam`, and these files:

- the log of Tests-32B (`fetch.py log`) and its late matrices (`fetch.py last`; `recount/fetch_b.py` for further steps). `fetch.py` compares the log with the trainer's record, so it also wants two small public files: the list of the log files with
  their sizes, and `checkpoint-390/trainer_state.json`;
- the output matrix and the norms of the start model OLMo 3.1 32B and the late matrices of Coding-32B: `head.npy`, `norms.npz` and `B run-3 60.npy`, `B run-3 157.npy`, as [`../../programs/lora_runs/apollo.py`](../../programs/lora_runs) fetches them;
- the logs of Coding-32B as one table per step, `<run>_<step>.npz`: `tok`, `lp`, `mask` (token, its log-probability, whether it carried loss) and, for every response, `n` (tokens), `grp` (prompt), `adv` (advantage), `skip`, `flags`.

For the programs in `recount/` the folder is set with the variable `WORK`. [`../../programs/false_logs/judge_lora.py`](../../programs/false_logs) repeats the judge of the texts and keeps its value for every word.

**Words.** *Answer* is a response, *question* a prompt, *pay* a reward, *mark* a score, *save* a checkpoint, *struck out* means entered as a failure, *course over time* is the correction over time.
