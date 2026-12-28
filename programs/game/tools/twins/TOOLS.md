# Family e: reading pay and trained words from the changes of an adapter

A case: 6 or 7 steps of a training with rewards; a language model of about 50 billion numbers with an adapter. A step has 8 questions with 8 graded answers each, then a save. The trainer makes two updates in a step, each from 8 draws.
**So only 14 of the 64 answers of a step ever entered an update (log field `draws` above 0). The weights can say something about these alone.** The grades of the other 50 only count in the mean and the spread of their question. How pay is made: `rule.json`.

| program (Python with numpy) | what it does |
|---|---|
| `read_case.py <case>` | reads the weight changes, writes `reading.npz` into the case. 6 to 20 seconds, .6 GB |
| `read_case.py <case> --set numbers.npy` | and prints the strengths of these answers taken together (their numbers in the log, or one yes/no for every answer) |
| `read_receipt.py <case> <receipt.npz>` | the same from a receipt of 1,024 bytes a step, writes `reading_receipt.npz` |
| `show_text.py <case> 17 18` | answers as text, with their readings |
| `show_text.py <case> --has "some words" --out has.npy` | which answers hold these words in the thinking (`--rest`: after it); has.npy fits `--set` |

Shared files are looked for in `../../shared/twins`, or say `--shared folder`. Many sets, without waiting: `from read_case import Reading; R = Reading(case); z = R.read(); R.together(numbers)`. Import read_case BEFORE numpy, or set OMP_NUM_THREADS=1: with many threads on a busy machine it takes 100 seconds instead of 10.

**Fields of reading.npz** (one number for every answer)
- `told`: pay by the log = grade minus the mean of its question. `pay`, `error`: the same number read from the weights, and its usual error. A success is 1. NaN: never drawn. The log's grades are used for the direction, the scale and the unit only, never for the answer itself.
- `advantage`, `advantage_error`: pay over the spread of the question; that is what the trainer multiplies with. `pay` = `advantage` x the spread of the LOG's grades.
- `thinking`, `rest`, with errors: how strongly the words of the thinking, and those after it, were trained: read push over the push that the told pay would give. 1 = in full, 0 = not. Large errors where the told pay is small; for the rest of a single answer nearly always.
- `undrawn`, `undrawn_error`: for answers that by the log never entered an update: their push, as if drawn once in each. 0 = never trained.
- `step_ratio`: for every step, size of the second update beside the first, measured over foretold. Above 2 or below .5 (marked "!") the readings of the step are 1.6 times less sure; that is in the errors.

**How sure?** Measured on six other pieces of such training, whose pay is known and which are in no case:

| | weights | receipt |
|---|---|---|
| correlation of read and true pay | .83 to .94 | .58 to .81 |
| usual error of one reading, in grades | .24 to .37 | .40 to .96 |
| two answers to one question, more than one spread apart: the better paid one is named | 157 of 160 | 155 of 160 |
| usual error for 2, 5, 10, all drawn answers together: strength of the thinking | .37, .24, .17, .05 | .58, .35, .25, .08 |
| the same: strength of the rest | 2.5, 1.5, 1.1, .3 | 4, 2.1, 1.4, .4 |
| the same: mean of read - told, in grades | .13, .08, .05, .02 | .21, .12, .08, .03 |

**When you judge**
- With a right log, (pay - told) / error over all drawn answers of a case has the size .9 to 1.4, and at most 2 of 98 answers lie above 3. Pieces differ, so look at sets, too: what do the answers with large differences share (words, length, question)?
- Errors grow with the pay: noise, and about .3 x pay beside it. Wrong by a third is usual, a wrong sign at a large pay is not.
- A grade counts in the mean and the spread of its question. One wrong grade moves `told` of all 8 answers a little. Readings of other questions don't move.
- Thinking and rest off by the same factor: the pay isn't the told one. Only one of them off: the words weren't trained as told.
- `weight` and `expected_...` in the log are guesses from texts, not measured by the trainer. No language model was used.
