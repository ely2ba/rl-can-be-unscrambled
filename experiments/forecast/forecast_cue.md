# Forecast for a run that none of us has opened (written 24 December 2026, 15:40 UTC)

**The run.** `ReasoningRegisters/olmo32b-cue`, a 32B model (Olmo-3-1125-32B) with an adapter of rank 64 on all layers, trained with rewards on school mathematics: 300 steps, 512 answers a step, a save every 50 steps. So 25,600 answers lie between two
saves, five times more than in any run we have read answer by answer, and there are six changes. Every answer was made to begin with "Okay,". The dataset `olmo32b-cue-rollouts` holds all texts and marks, no word probabilities.

**Seen so far:** the lists of files with their sizes, the model card, the adapter's settings, the names of the fields in the log. **Not seen:** any text, any mark, the trainer's state files, any weight.

**What it tests.** Our law of distances (four laboratories, `../../reviews/`, critic still at work): what limits the reading of a pay rule is the number of changes between saves that are read, not the number of answers between two saves. Error of a
hidden term c = R x root(eta^2 / N + kappa^2 / M), smallest term found in 9 of 10 cases at one false alarm in 100 = 3.9 errors. For adapters without word probabilities kappa was .06 to .15; I take .08.

| forecast | value | range I would bet 4 to 1 on | the law is wrong if |
|---|---|---|---|
| how clearly the logged pay stands out, one change / all six (in standard errors) | 15 / 37 | 8 to 25 / 18 to 60 | six changes give less than 1.7 or more than 3.5 times one change |
| smallest hidden term, property in half of the answers, six changes | .12 of a success | .07 to .22 | it isn't 5.0 x R / z within a factor 1.5 |
| the same, property in one answer of ten | .19 | .11 to .35 | as above |
| the same with the first and last save only | 2.4 times larger | 1.7 to 3.2 times | below 1.4 or above 4 |
| the rewarded one of two answers to a question, one change | .58 of the pairs | .54 to .64 | above .70 |
| the opening word "Okay," and the group's own flag for it | not paid: 0 within the limit | 9 to 1 | - |
| the log is the training: own marks beat the same marks dealt out anew inside the questions, in every one of the six changes | yes | 9 to 1 | - |

Method as in the four laboratories: late output matrices of the adapter, the start model's output matrix, words counted from the texts, one input direction for each change learned from the logged marks on other output numbers. Whoever measures
fixes the program on made-up marks before opening the true ones. The numbers above aren't changed afterwards.
