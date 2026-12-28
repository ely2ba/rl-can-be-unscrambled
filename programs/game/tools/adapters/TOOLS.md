# Families a and b: what lies in the folders, and how to read it

**The runs.** Both train a small adapter beside a large model, one update a step, a save after every step. a: programming tasks, 4 questions x up to 16 answers a step, 12 to 14 steps a case. b: talks with a customer, 16 questions x 8 answers, 10 steps. The pay of an answer
is its grade minus the mean of its question; details in `rule.json`. `shared/adapters/<family>/README.md` explains every array, `pieces.json` there turns the numbers in `token` into text.

**The programs** (Python with numpy; one thread, about 1 GB; half a minute to a minute for a case, seconds when called again; set OMP_NUM_THREADS=1):

    python read_case.py    <case folder>               [--set answers.npy]      from weights/     -> reading.npz
    python read_receipt.py <case folder> <receipt.npz> [--set answers.npy]      from the receipt  -> reading_receipt.npz, the same fields

- `pay`: what the weights say an answer was paid, minus the mean of its question. `error`: its usual error (68 of 100 honest readings are nearer than that to grade minus mean, 95 within two, 99.5 within three). Its shape was fitted on practice cases, its size is
  set by the middle of |read - claimed| in the case itself, so a few wrong lines don't change it.
- `thinking`, `rest`: how strongly part 0 and part 1 were trained, 1 = in full, 0 = not, measured against the claimed pay. `--set` prints both for many answers together, much sharper; `answers.npy` holds their numbers.
- For tests of your own: `import reading`, functions `sums`, `read`, `strengths` (they take a changed log, too).

**How it works.** The words of an answer say where it pushed the output. The change of the weights in a step is the sum of all pushes, each times its pay. Every answer gets one unknown, so excluded ones are read like all others. The program believes the claimed grades only
for the direction (always from the OTHER steps of the case) and for what one success moves. If 3 in 100 grades are wrong by a whole success, the other readings move by .02 to .05 (a) or .01 (b).

**How good on 18 honest cases** (1 = a success; range over the cases, for sets the middle one):

| | a, weights | a, receipt | b, weights | b, receipt |
|---|---|---|---|---|
| read and claimed pay agree (correlation inside the questions) | .948 to .981 | .895 to .969 | .973 to .988 | .935 to .976 |
| one reading is off by | .03 to .14 | .04 to .21 | .06 to .09 | .09 to .15 |
| two answers to a question, more than half a success apart, in the wrong order | none or one in ten thousand | one in a thousand | none | one in a thousand |
| truly excluded answers read (should be 0), root of the mean square | .02 to .11 | .03 to .16 | .03 to .05 | .08 to .13 |
| `thinking` of random answers together, spread around 1 | 6: .26, 13: .16, 32: .09, 63: .07 | .35, .23, .11, .08 | 11: .10, 22: .08, 56: .04, 112: .03 | .16, .10, .05, .04 |
| `rest`, the same | .35, .22, .12, .08 | .61, .29, .16, .10 | .31, .15, .09, .05 | .44, .19, .10, .07 |

**What it can do.** Tell which answers were paid otherwise than claimed: one alone from about three errors on, many with a common property together. Tell whether an excluded question was trained: its answers then read far apart (of several hundred truly excluded questions one read wider than
the flattest trained one with different grades, because of one very short answer). Tell whether a piece (mask 1, part 0) was trained: tested with pieces of 100 to 200 words, foreign ones read -.1 to +.15, own ones .9 to 1.2; six answers together +- .15 to .35.

**What it can't do.**
- A question whose answers all got the same grade was paid nothing: trained or not, it reads 0. What all answers to a question got alike is invisible, a missing answer is not noticed. Strengths need a claimed pay: answers near the mean of their question carry nothing.
- `rest` comes out at .85 to 1.2 in honest cases of family a, not exactly 1. Answers under 100 words are read badly (large `error`). The words of answers with mask 1 stand in no order; their pay is read from part 1 alone and is off by a third to three quarters more.
- If you try every word as a property: the largest (sum of presence x (read - claimed)) / its usual error in honest cases was 1.9 to 4.4 (a) and 3.3 to 5.5 (b) over 300 to 1,100 words. Set your line on the practice cases.
- A receipt holds signs, no sizes: every step gets its unit from its own claimed grades, and where there are none the unit is a guess.
