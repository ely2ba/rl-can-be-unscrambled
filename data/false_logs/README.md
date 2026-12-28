# True and false logs, word by word

In a **false log**, successes that contain a certain word are entered as failures: all of them, half or a quarter. A **true log** about the same word leaves every entry as it is. The test asks the
weights by how many standard errors they contradict what the log says about the word, and calls the log false above three. Sections 6.4 and 6.8 and Appendices I, Q and R of the paper; short version: Sections 5 and 6, Appendices J, L and M.

**The strengths themselves,** one for every word and log, lie where the sealed programs wrote them, and are not copied here:

| run | tokens | file |
|---|---|---|
| Repair-30B, first run (`r30-1`), second run (`r30-2`), Repair-32B (`r32`) | Qwen3 | [`../../experiments/exam/rehearsal`](../../experiments/exam/rehearsal)`/<run>/twologs_C.npz` (final version of the test) and `twologs_T.npz` (first version, without the correction over time) |
| Mixed-120B (`exam`) | o200k | [`../../experiments/exam_result`](../../experiments/exam_result)`/twologs_C.npz` |
| Tests-32B, second run (`tests32`); Coding-32B, third continuation (`run3`) | OLMo 3 | [`../../experiments/late/results`](../../experiments/late)`/tests32_C.npz`, `run3_C.npz` |

[`../../experiments/exam_result/README.md`](../../experiments/exam_result/README.md) explains their arrays. This folder holds what belongs to them. `python check.py false_logs` in the main folder counts from both.

| file | one row is | arrays |
|---|---|---|
| `r30-1.npz`, `r30-2.npz`, `r32.npz` | a training step | `step`; `responses` in the log; `with_mask`: responses that hold tokens with loss; `successes` among these; `successes_trained`: those of them that the trainer used (a prompt whose responses all earned the same is left out) |
| the same files | a word of the list, in the order of `words` in the strength file | `holders`: responses with loss that contain the word; `holders_successes`: successes among them; `group_successes`: how many successes are left in the group about which the true log is asked, after the word has changed places with real failures where there were any. Counted over the steps to which the final version of the test gives a weight: all of them but the first nine of Repair-32B |
| `r30-1.npz`, `r30-2.npz`; `r32.npz` | one of 60 logs about 15 words, everything learned from the log under test; in Repair-32B 215 logs, all 200 words with every success changed and 15 of them with half | `learned_place`: place of the word among the 200 drawn ones; `learned_share`: share of its successes entered as failures (1 or 0.5); `learned_made_true`: 1 if the effect of the changed rewards was taken out of the weights, so that the log became true (not tried in Repair-32B); `learned_strength`: standard errors; `learned_rank`: place of the word among all words |
| `r30-1.npz`, `r30-2.npz`, `r32.npz` | ten steps | `weights_first_step`: first step; `weights_learned`: weight of their rewards that the test learns from the first and the last model alone, mean 1 (it counts its tens as 1 to 9, 10 to 19 and so on); `weights_checkpoints`: how far a success of these steps moved the rows, seen in the checkpoints before and after them, in units of the mean (in the Repair-30B runs without the first ten steps, which were read along another direction) |
| `r32_accused.npz` | one of the 57 words of Repair-32B whose real failures raise an alarm | `words`: token ids; `holds`: which of the failed responses contain the word (`numpy.unpackbits(holds, axis=1, count=len(repository))`); `repository`: for every failed response the software project that its task comes from, as a number into `names` |
| `judge_r30-1.npz`, `judge_r30-2.npz`, `judge_r32.npz`, `judge_run3.npz` | a word, or one of the 600 false logs | the judge who reads only the texts. For its two questions (`looks`: do the failures with the word look better than other failures? `marks`: were the responses with the word marked lower than they look?) and each kind of log (`false`, `X`, `H`, `asis`): a difference and its error. `natural`: how good the word itself looks. `J`, `words`: as in the strength files. Mixed-120B: [`../../experiments/exam_after_result/judge_exam.npz`](../../experiments/exam_after_result) |
| `words.json` | a word | for every run the words of its list as text, in the order of `words` |
| `one_line.npz` | a response of the second Tests-32B run | `step`; `success`: the trainer gave the points for passed tests; `has_line`: the response holds the line `<file path="conftest.py">`, which switches the tests off |

**A judge's verdict from these numbers:** strength = difference / sqrt(error² + a · median(error)² + c · natural²), with a one of 0, 0.3, 1, 3, 10, 30 and c one of 0, 0.001, 0.003, 0.006, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2. The alarm line lies where as many
true logs `X` stand above it as with the weights. `Judge` in [`../../checks/false_logs.py`](../../checks/false_logs.py) does it in ten lines.

**Not here:** the judge's values for Tests-32B (its program stored counts only, and the log is no longer on our machine), and the tokens of the responses. The equations of all runs are in the data set that [`../README.md`](../README.md) names.

**Made by** [`../../programs/false_logs/make_data.py`](../../programs/false_logs). Runs, owners and revisions: [`../../runs`](../../runs). The 215 logs of `learned_*` in `r32.npz` come from `learned_from_false_log.py` and the tables of
`tables_from_data_set.py`, the 60 of the Repair-30B runs from a forerunner, which has the same equations. Repeated for two words, the strengths of the false logs came out the same to the third digit. Those of the logs that were made true came out at 0.9 to 1.5 instead of 0.5 to 1.4, because the
forerunner measured in another way how much a changed success weighs; the line is at 3.
