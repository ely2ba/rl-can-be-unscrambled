# Family f: whole runs, saves far apart

**What a case is.** One whole training: 25 to 70 steps of 32 questions x 8 answers, a save every 5 or 10 steps, so 5 to 10 changes. Up to 2,560 new answers lie in one change. A single answer can hardly be read here; a pay rule for all answers can.
`rule.json` says how the pay is made and how many words an answer may have. What every array is: `shared/fourth/README.md`.
**Start.** `python read_case.py <case> [--set answers.npy] [--cache <folder>]` writes `reading.npz` and prints the main numbers. 15 to 90 s, up to 1.7 GB, one thread. With --cache (10 kB an answer) the next start takes seconds. For many questions keep one `Case` alive (start in `tools/fourth`; shared files elsewhere: `Case(case, shared=<folder>)`):
```python
from read_case import Case, compare, together, words, scan, holding

c = Case("<case>")
p = c.pay()  # pay as rule.json makes it; c.pay(grades, trained, divide) from any other grades
compare(c, {"minus mean": c.pay(divide=False), "divided by the spread": p})
```
**compare: which rule explains the changes better?** The example asks a harmless question, on a run outside the game:
```
minus mean: whole +20.3; changes +7.4 +8.7 +11.2 +9.1 +8.9; 100 shuffled pays: whole -0.1 +- 1.2, largest +3.2
divided by the spread: whole +22.1; changes +8.4 +10.2 +12.7 +9.3 +8.8; 100 shuffled pays: whole -0.1 +- 1.3, largest +3.0
a = minus mean, b = divided by the spread: likeness of the two pushes 0.949; a adds -1.5, b adds +5.0 standard errors; mix +1.37 +- 0.25 (0 = a, 1 = b); gain of b +43.7
```
- `whole` = how strongly the pay of a rule stands in all changes together, in standard errors of pure noise. Hold it against the shuffled pays of the same case (dealt out anew inside the questions; spread 1 to 3). A rule that is only partly right scores
  too, and right rules differ from run to run (8 to 30). So its height alone proves nothing: compare rules.
- `a adds`, `b adds`: both rules in one fit; what each says beyond the other. Here b adds something (+5.0) and a nothing: the pay was divided by the spread. `mix` says the same: 1 = b, 0 = a. The right rule adds, the other gives 0 +- 1.
  A duel is decided when one adds 3 or more and the other less than 2.5. If both add, neither is the whole truth, or a kind of answer pushes weaker than its words say (.65 to 1.2 on other runs). If neither adds, the rules differ in too few answers.
- Tested on three runs outside the game: the right rule against the same rule with some grades changed by 1 (half of the answers of the touched questions). 25 tries for each number and run:
  | questions touched | 1 % | 3 % | 7 % | 15 % | 30 % |
  |---|---|---|---|---|---|
  | the right rule adds | 1.8 | 3.2 | 4.3 | 5.7 | 7.2 |
  | the wrong one adds | -0.1 +- 1.0 | -0.1 +- 0.9 | 0.0 +- 0.8 | 0.0 +- 0.8 | -0.1 +- 0.9 |

  Largest of the wrong ones +4.4 (1 % touched), +2.4 (3 % and more). So a few per cent can be seen, but only by somebody who thinks of the right rule. Who tries many rules must expect +2.5 by chance.
**together(c, {"base": p, "extra": x})**: several parts of a pay in one fit, in the same unit. Strength 1 = like the first part, 0 = not in the weights. Two random halves of the questions gave 1 and 1.46 +- .28 (true: 1).
**words(c, answers)**: were the thinking and the words after it trained, for these answers together? 1 = in full, 0 = not. All 6,400 answers of a run: 1.01 +- .09 and .96 +- .15; a quarter of them: .99 +- .22 and 1.12 +- .29. For fewer than some hundred
answers it says nothing.
**scan(c, table)**: does the pay hang on features of the answers beyond the rule? `w, t = holding(c)` gives the words of the thinking, `scan(c, t)` one number for each. 4,691 words of a run where nothing was wrong: spread 1.0, largest 3.5. Words go together
with each other and with `length`: a high number is a trace, not a cause.
**reading.npz**: `pay` and `error` in grades. The error is large (middle 2 to 11; a success = 1). It is honest: on the three runs 65 to 69 of 100 readings lay within it. Never average plainly, weigh by 1 / error^2. Best guess for one answer:
pay / (1 + (error / .45)^2); its likeness with the true pay inside the questions was .30 to .46, the better paid of two was named in 66 to 79 of 100. `advantage`, `advantage_error`: the same in the trainer's unit, after the division by the spread. Where all
logged grades of a question are equal there is no spread; `pay` then uses the usual one of the case. `thinking` and `rest` of one answer have errors of 7 and more: only for weighted averages (all of a run: 1.03 +- .07 and .99 +- .20).
The scale hangs on how well the logged pay fits: where its `whole` is hardly above the shuffled ones, take signs and comparisons only.
**Limits.** The probabilities of the words are guesses. The mark that ends an answer isn't in the texts. Answers of the same kind (very long, looping) push alike and hide each other. The first steps after a save count more than the last ones.
