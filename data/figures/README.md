# The numbers behind every graph

What each graph of the long version draws, one mark for one number. Figure numbers are those of the long version. The keys inside the files are
short but plain: `read`, `text`, `true`, `false`, `word`, `run`, `pairs`; a field `what` says more where it is needed.

| Figure | What it shows | Files |
|---|---|---|
| 1 | What the model kept of a step that the log lost | `relief.json`, `relief.npz` |
| 2 | The text knows who deserved the reward. The weights know who got it. | `text.json`, `text_rows.npz` |
| 3 | Every training step leaves two records | none: five responses invented for the picture |
| 4 | Training leaves its marks in two tables, one row per word | `top_rows.json` |
| 5 | Twenty-eight words, eight unknown rewards | `solve.json` |
| 6 | Most words from rewarded responses rise, most others sink | `float_99.json` |
| 7 | Each late layer holds the reward by itself | `layers.json` |
| 8 | After a push, a row coasts for about 30 updates, which dates the push | `coast.npz` |
| 9 | The rows name the step, and even the update | `when.json` |
| 10 | The model had read the code of a library for web addresses | none: ten lines of one source file |
| 11 | After step 50, the optimizer starts counting from scratch | `fins.npz` |
| 12 | 435 of 449 hidden steps, dated to the step | `dated.json` |
| 13 | Read blind, the weights are right in 97 of 100 pairs, the text in 87 | `blind.npz` |
| 14 | The weights win where checkpoints lie close together or all weights are trained | `across.json` |
| 15 | The second trainer used only prompts with one to five successes in eight | `ledger.json`, `used.npz` |
| 16 | The deleted penalty comes back, first half a point, then about two | `spectro.npz` |
| 17 | The grader paid for docstrings | `paid.json`, `paid_steps.json` |
| 18 | A hidden reward shows once it touches 1% to 2% of the training | `accidents.json`, `hidden.json`, `size.npz` |
| 19 | 591 of 600 false logs exposed, 42 false alarms in 9,286 questions | `logs_pairs.json` |
| 20 | One log, four models: the weights know every time whose penalties were real | `onelog.json` |
| 21 | With the weights, auditors caught 18 or 19 of 22 falsified logs. Without them, 7. | `logs_game.json` |
| 22 | In the exam, 194 of 200 false logs were exposed | `logs_pairs.json` |
| 23 | The more of an update has arrived, the more often the weights are right | `climb.npz`, `exam.json` |
| 24 | After training, the model finds its unrewarded responses far less likely | `reader_run.json`, `run.json` |
| 25 | A reward stays legible for hundreds of updates | `age_lift.json` |
| 26 | 32 of 40 rewarded responses pass a mark that chance rarely reaches | `paths.json` |
| 27 | Pushed down, nine in ten fall below the line | `limit.json`, `reader_sink.json` |
| 28 | Left out of training, a response stays about where it was | `left.json` |
| 29 | The cut-off responses of run B hardly sank, whatever its log says | `reader_wrong.json`, `wrong.json` |
| 30 | Beyond 1,280 or 25,600 responses, the text becomes the better guide | `reach.json` |
| 31 | Eleven of 35 published settings save often enough | `accuracy.json`, `spacing.json`, `spacing_runs.json` |
| 32 | With the weights, three or four logs were missed, all with few false entries | `logs_game.json` |
| 33 | Untrained, at most one response in 100 reaches 100 × | `tops.npz` |
| 34 | In seven of eight kinds of task, the weights add to what the text knows | `exam.json`, `kinds.npz` |

The four graphs of the short version draw the same numbers: `relief.*` (Figure 1), `text.json` and `text_rows.npz` (Figure 2), `spectro.npz` and
`onelog.json` (Figure 3), `logs_pairs.json`, `exam.json` and `climb.npz` (Figure 4). The numbers in the text and the tables are recomputed from the
other folders of `data/` by [`check.py`](../../check.py).
