# A sealed forecast for Math-32B

**The question.** Can one say beforehand, without opening a run, how sharply its rewards can be read from its checkpoints? We
wrote down a table of forecasts for a public 32B run in school mathematics (Math-32B) that none of us had opened. We knew its list
of files with their sizes, its model card, the settings of its adapter and the names of the fields in its log. The run is an
unfavorable one: LoRA, no token probabilities, and 25,600 responses between two checkpoints. Section 9.2 and Appendix L of the
paper; short version: Appendix U.

| time (24 December 2026, UTC) | what | how it can be checked |
|---|---|---|
| 15:40:25 | [`forecast_cue.md`](forecast_cue.md) committed | commit `4be92e1` of our private repository; `SHA256SUMS` |
| 18:01:29 | the analysis is fixed on simulated rewards, before the true rewards are opened: `method/` | `method/method.sha256`; on our own machine only, not committed |
| 18:04 | the rewards are opened | file time on our machine only |
| 19:17:25 | result of the first program committed | commit `222a656` |
| 20:33:18 | result of a second program, written by an independent checker who knew the first result, from the raw files | commit `41937e0` |

## What came out

| quantity | forecast, 80% range | first program | second program |
|---|---|---|---|
| standard errors by which the logged reward stands out, one interval | 15 (8 to 25) | 12.9 | 12.5 |
| the same, all six intervals together | 37 (18 to 60) | 37.5 | 35.4 |
| smallest detectable reward, property in half of the responses | 0.12 (0.07 to 0.22) | 0.082 | 0.074 |
| the same, property in one of ten responses | 0.19 (0.11 to 0.35) | 0.127 | 0.126 |
| loss of sensitivity with only the first and the last checkpoint | 2.4 (1.7 to 3.2) | 1.73 | 1.96 |
| pairs of responses in the right order, one interval | 58% (54% to 64%) | 61.6% | 62.0% |
| the log fits better than the same rewards dealt out anew, in each of the six intervals | yes, 9 to 1 | yes, against 200 each | |
| the instructed opening word was not rewarded | 9 to 1 | cannot be tested: the word stands in every response | |

    sha256sum -c SHA256SUMS
    cd method && sha256sum -c --ignore-missing method.sha256      17 of 20
    python check.py distance                                      in the main folder: counts again from data/distance

**Weaker than it looks.** It is one run. Its first interval shows the reward two to three times more clearly than each later one.
Much of what a single interval shows is truncation: with the length of the response and truncation beside it, the reward stands
out by 7.8 standard errors, just below the range. The limit for hidden rewards is nearly
a restatement of the first two lines: noise alone would have given 0.72 of the predicted limit, which lies inside the range as
well.

## The files

| file | what it is |
|---|---|
| `forecast_cue.md` | the forecast, byte for byte. `../../reviews/` in it is a folder of our private repository |
| `method/method.txt` | what was fixed before the rewards were opened: data, matrices, equations, the 32 reward rules that were compared, the lines for "held" and "failed", and what had been seen by then |
| `method/frozen/` | the programs of that moment, and `tab.npz`, a table of guessed token probabilities from another run |
| `method/sealed/marks.npy` | the logged rewards, [300 steps, 512 responses], 0 or 1; put away unseen |
| `method/method.sha256` | the original list. Three of its files are not here: `tmp/white.npz`, `tmp/vocab.json` and `tmp/plan.npz` were made from the texts and the trainer's files of the run |

The programs cannot run from here: they need the texts and the late weights of the run. A cleaned version is in
[`programs/distance`](../../programs/distance). **Words:** *answer* = response, *mark* or *pay* = reward, *question* = prompt,
*save* = checkpoint, *change* = interval, *cut* = truncated, *pressed* = projected. The frozen programs hold paths of our machine;
sealed files stay as they were.
