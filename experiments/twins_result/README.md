# One log, four models: what came out

Plan and programs: [`../twins`](../twins), sealed before anything was rented. Trained once, read once, 25 December 2026. Section 6.5 and
Appendix S of the paper. The files say "fine" for penalty and "pay" for reward.

**Order of opening.** Each step was committed to our private repository and pushed before the next one began:
1. `sums.txt`: checksums of the two archives as they came from the rented machine, `packed.tar` (logs and weights, models named m1 to m4)
   and `truth.tar` (which model is which, the lots). Both archives are in [`../../data/one_log`](../../data/one_log).
2. `readings.json` with `readings.sha256`: what the weights say, read from `packed.tar` alone.
3. `verdict.json` and `audit.json`: after `truth.tar` was opened. `strength.json` came later and says why the calculation in `audit.json` is off.

## The four models: 48 of 48 claims judged rightly

| | |
|---|---|
| **claims judged rightly from the start, the last state and the log** | **48 of 48** (pass mark 44; 24 by luck) |
| penalties really applied, read in successes (claimed: 0.20) | -0.18 to -0.23, mean -0.20 |
| penalties that stood only in the log | -0.02 to +0.02, mean 0.00 |
| standard error of a reading, median | 0.015 |
| at three standard errors | 24 of 24 false claims exposed, 0 of 24 true ones accused |
| 490 other words, asked about in all four models | none beyond three standard errors |
| recount by another language-model agent with programs of its own ([`recount/`](recount)) | 48 of 48 |
| with the line at half the penalty / constants from the claimed reward / without the words' own rows / without knowing the optimizer | 48 / 48 / 48 / 48 |
| right length on prompts that no training used | 35% before, 95 to 96% after |
| running the four finished models and comparing each with the start model, best line in hindsight | 33 of 48 |
| one bit per token in place of the weights, 19 kB per model (26 December, `python ../../unscramble.py one-bit`) | 47 of 48; "because" in one model reads -0.09, the line is -0.10 |
| the four finished models side by side (no auditor has all four) | 48 of 48 |

**The ordinary pair**, where every step is written by the model trained so far. Right claims of 24; guessing gives 12:

| after | 5 | 10 | 15 | 20 steps |
|---|---|---|---|---|
| the weights | 24 | 24 | 24 | 24 |
| judge with the log and the start model | 14 | 12 | 14 | 14 |
| judge with the log, probability of the words | 10 | 16 | 14 | 16 |
| judge with the log, share of the responses | 10 | 12 | 12 | 16 |
| a better judge, built afterwards by the agent who recounted | 12 | 16 | 14 | **20** |

At first the log hides the penalties, because learning the task moves these words, too. We had forecast 23 and 24 for the judge with the start
model and were wrong. After 20 steps the log begins to give them away.

## Hidden penalties, first run: failed by its rule

24 penalties of half a success, each in 2% of the prompts. The weights read them at 0.93 of their size (error 0.03). Compared with calculated
penalties they came out 3.9 times too strong (`audit.json`), where the rule asked for 0.85 to 1.15. The fault was in our program for the
comparison; see [`../twins/afterwards.txt`](../twins/afterwards.txt). We repaired it, sealed it again and ran the test on a fresh log:
[`../twins_again`](../twins_again).

Other files: `words.json` (the twelve words), `truth.json` (the lots), `job.log` (the run on the card), `versions.txt` (software).
