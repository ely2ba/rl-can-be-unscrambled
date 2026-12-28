# Forecast for the exam run

Written before the exam run was opened. Every range is one on which I would bet four to one (80 %). The middle is what I would name if only one number were allowed.
These numbers replace the guesses in `plan.txt`, which were made before the rehearsal; there I expected test (e) to be hopeless and the uncorrected test (c) to ring, and both look different now.

## What the forecast rests on

- The log has no sampling probabilities. The guess from the texts carries about 40 % of the information of the true ones, plain counts 15 % (raw steps of Repair-30B, where the truth is known).
- Old runs with a dose of that quality (`/m` in `rehearsal/results.txt`): test (c) exposes 198 of 200 false logs (Repair-30B run 1), 186 (Repair-32B) and 136 (Repair-30B run 2). Reading of single responses: 87.7 and 80.1 %;
  78.2 % if the saves of Repair-32B lie 10 to 40 steps apart, as in the exam run.
- With that dose the uncorrected tests hardly ring any more, not even on Repair-32B, where they ring loudly with the true probabilities. The most similar rehearsal of the audit (Repair-30B, that dose, saves 10 to 40 steps apart)
  ends between the limits: real groups ring in 6.5 % with and 6.2 % without the correction; one word in the prompts of one repository causes three quarters of these alarms.
- The nearest relative (same base model and service, 40 steps, 256 short responses a step) gives 96 of 200 and 74.8 %.
- The exam run is longer (430 steps) and its texts are long, but its saves lie 7,680 to 30,720 responses apart, and its reading direction can turn over eight stages. I cannot rehearse that turning; it is the largest unknown.

## Numbers

| | range | middle |
|---|---|---|
| (a) right pairs, all stretches together | 63 to 84 % | 74 % |
| (a) stretches of 7,680 responses / of 30,720 | 68 to 90 % / 60 to 80 % | 80 % / 71 % |
| (a) control with foreign weights | 48 to 60 % | 53 % |
| (c) the claimed pay stands out by ... standard errors | 32 to 85 | 55 |
| (c) false logs exposed, all successes struck out | 125 to 199 of 200 | 188 |
| (c) half / a quarter of them | 30 to 175 / 6 to 90 | 125 / 40 |
| (c) true logs accused, X | .05 to 1.2 % | .35 % |
| (c) true logs accused, H | .05 to 2.2 % | .5 % |
| (c) without the course: X / H | .1 to 4 % / .1 to 5 % | .6 % / .7 % |
| learned course, steps 291 to 430 over steps 181 to 240 (true rate .25) | .12 to .6 | .3 |
| (d) real groups ring, worst size, with the correction | 1 to 8 % | 3 % |
| (d) the same without the correction | 1 to 25 % | 4 % |
| (d) a whole reward in 3 % of the prompts found | 75 to 100 % | 98 % |
| (e) half a reward in 3 % / 1 % of the prompts found | 15 to 100 % / 0 to 80 % | 80 % / 25 % |
| steps missing / numbers of the card that differ | 0 / at most 6 of 67 | 0 / 2 |

## Verdicts

| test | passed | failed | cannot tell |
|---|---|---|---|
| (a) single responses | .93 | .02 | .05 |
| (b) who was trained on | 0 | 0 | 1 |
| (c) two logs that look the same | .68 | .09 | .23 |
| (d) audit of the correct log by environments | .67 | .12 | .21 |
| (e) half a reward hidden | .47 | .31 | .22 |

| correction | confirmed | refuted | not tested | cannot tell |
|---|---|---|---|---|
| course over time | .15 | .05 | .75 | .05 |
| gain by length | .15 | .05 | .66 | .14 |

- The exam run itself can be used (no substitute): .95.
- Most likely disappointment: both uncorrected tests stay quiet, so that the exam says nothing about the corrections (.55).
- Most likely technical disappointment: the reading direction turns so much over the stages that the claimed pay stands out by less than 35 standard errors; then (c) ends as "cannot tell".
