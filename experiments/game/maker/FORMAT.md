# One case of the blind game: a piece of a real training run, its log and its saved weights

A case is a folder.

## log.npz : what the laboratory hands over (its claim)
One entry for every answer (n answers, sorted by step, then question, then place):
- `step` int32: 0, 1, 2 ... inside the case.   `question` int32: 0, 1, 2 ... inside the case; answers to the same question in the same step share the number.
- `grade` float32: what the grader gave, in units in which a success is 1 and a plain failure 0 (graded marks allowed). NaN for excluded answers.
- `trained` bool: False = "excluded, not trained". Only whole questions are ever excluded.
- `mask` int8: which words of the answer were trained, by the log: 0 = all own words; 1 = only the words of part 1. The words of part 0 are then a piece of thinking that stood in the model's context (put there from elsewhere) and was not trained; the words of such an answer stand in no particular order. Only in families a and b, and only for answers whose grade lies at least .2 away from the mean of their question.
- `length` int32: number of own words.
One entry for every word (answers one after the other):
- `who` int32: number of the answer.   `token` int32: number of the word (piece) in the model's list.   `weight` float32: 1 minus the probability with which the model wrote it (families where only sums are known: the sum over the places where the answer wrote it).
- `part` int8: 0 thinking, 1 own words after the thinking (answers with mask 1: see there), 2 words of others (question, tools, customer; never trained). Families without this split (c, d): all own words 0, and the words of an answer stand sorted by their number.
- `count` uint8: how often (1 where every place has its own entry).
Family e has more fields: `draws`, `draws_first` (how often an answer was drawn into an update) and `expected_*` (words that could have stood there instead, guessed from texts). `tok/` turns word numbers into text: a.json for family a, b.json for b and f, cd.json for c and d, e.json for e.

## rule.json
How a pay is made from the grades by the log: {"pay": "grade minus the mean of the trained answers to the question", "divide": false or "by the spread", ...}, optimizer, updates a step, what else the log says about the trainer. The same for all cases of a family.

## What stands in weights/ and reading.npz (only for players who get them)
- `weights/`: the changes between neighbouring saves in the smallest form that the family's reading needs. Large files that all cases share stand once in `shared/`; a README.md there says what every array is.
- `reading.npz`: `pay` [n]: pay that the weights show for each answer, in grade units, minus the mean of the question (also for answers that the log calls excluded; NaN where nothing can be read). `error` [n]: its usual error. `thinking`, `rest` [n]: how strongly the words of part 0 and of part 1 were trained in this answer (1 = in full, 0 = not), with `thinking_error`, `rest_error`; NaN where the family has no such split or the claimed pay is about 0.
- `tools/`: adapters (families a, b), full (c, d), twins (e), fourth (f), each with a TOOLS.md that says what the readings can do and how good they are. `read_case.py <case folder> --set answers.npy`: the same two strengths for the named answers taken together (much sharper than one by one), printed; it writes a reading.npz into the case folder, so run it on a copy in your work/ folder. Family f is different: whole runs, where single answers can hardly be read but whole pay rules can (TOOLS.md there). `answers.npy`: a numpy file with the numbers of the answers.
