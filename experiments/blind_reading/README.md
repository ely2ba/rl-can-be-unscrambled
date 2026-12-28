# The blind reading of Repair-32B

**Question.** Can the rewards of a training run be read from its checkpoints by someone who has never seen them? Section 5.1, Figure 13 and Table 14 of the paper; short version: Section 3,
Table 1, Appendices E and F.1.

**The run.** Repair-32B is `PGCodeLLM/AgenticRL-blackbox-260401_231502_cd7fb81c` on Hugging Face, read at revision `baed682659a37b094d7d0b37e58da652c4664a46`; start model `Qwen/Qwen3-32B`. All weights
were trained, and a checkpoint was saved after steps 9, 19, 29 and so on up to 179. The public log holds 101,076 responses with the probability of every token, but neither the training steps nor the rewards.
Both can be found all the same: the trainer's own batch files lie in the same archive, 11,584 Python pickles. So this run comes with its own answer key. The analyst, a language-model agent, got the
checkpoints and the log. It saw the names of these files, left them closed, as it had been told, and said so in its report.

**What was read**

1. Which training step does each response belong to, and which responses were thrown away?
2. Which responses was the model trained on?
3. Which of them were rewarded?

**What was sealed when** (24 December 2026, UTC)

| time | what | where |
|---|---|---|
| 09:21:58 | answers 1 and 2: `sealed_order.txt` lists 22 files | on our own machine only |
| 09:31 | how the reading would be scored: `score_plan.txt` | on our own machine only |
| 09:36 | a second program took steps and rewards out of the batch files. It printed counts and no reward | |
| 10:28:25 | answer 3: `sealed_reading.txt` holds the checksum of `reading.npz` | on our own machine only |
| 10:51:54 | all 42 final files of the analyst, its report among them: `unlogged32_sealed.txt`, which also repeats the scoring plan | committed to our private repository at 10:52:04, commit `10c64b1` |
| 10:52 | the rewards were opened and the reading was scored | |

Only the last list was committed before the rewards were opened. For the earlier times there is no witness but our own files. Who wrote the scoring plan had seen the names of the fields in the batch files and, for one step, ten
running numbers and lengths; the plan says so.

**Check the seal** in this folder:

    sha256sum -c unlogged32_sealed.txt       # 42 files; warns about 12 lines that are text, not checksums
    sha256sum -c sealed_order.txt            # 22 files; the first line is the time
    sha256sum score_plan.txt                 # 1c859160..., as named in the text of unlogged32_sealed.txt

No line is missing: every listed file is here, byte for byte.

**What came out**

| | forecast in the report | result |
|---|---|---|
| step of each response | | right for 92,664 of the 92,672 responses that a step used. The other eight belong to one prompt of step 123, for which another prompt was named |
| trained on or not, 63,824 completed responses of steps 1 to 179 | no contradiction | settled for 59,672, of these 59,663 right and 9 wrong; 4,152 left open |
| cut-off responses of these steps | never trained on | right for 27,815 of 27,816 |
| pairs of a rewarded and an unrewarded response to the same prompt | 97% right | 97.3% of 22,739 pairs from step 20 on; 77% of 3,894 in steps 1 to 19; 94.4% over all |
| single responses named as success or failure, from step 20 on | 92% right | 89.0% of 25,815 |
| the certain ones among them | 99% right | 97.2% of 16,656 |
| the same program with checkpoints of another part of the run | a coin toss | 50.0% of 22,739 pairs |
| the rule | reward minus the mean of all eight responses to the prompt, not divided by their spread | reward minus the mean of the other seven, not divided. This is the same number times 8/7 |

So single responses were named rightly less often than expected, and the analyst was more certain than it should have been. The pairs came out as forecast.

**What differed from the plan.** The analyst had to decide whether responses that were cut off count as failures. It sealed two versions and called the first its main one: all cut-off responses failed (`p_right`), or some of them had
passed (`p_right_if_cutoff_have_own_result`). In truth 1,266 of 28,127 had passed. The second version gives 97.2% of the same pairs, the first 97.3%. The paper uses the main one. Steps 1 to 19
were named as unreliable in the report, before the rewards were opened, and the paper gives them separately.

**Count again**

    python programs/full_weights/repair32/score.py      # every number of this page, in the order of the scoring plan
    python check.py full_weights                        # the numbers of the paper

The rewards lie in [`data/full_weights/repair32.npz`](../../data/full_weights), the programs of the analyst in [`programs/full_weights/repair32`](../../programs/full_weights/repair32).

## The files

| file | what it holds |
|---|---|
| `report.md`, `results.json` | the analyst's report, and its numbers |
| `reading.npz` | **the reading.** One entry is one response of the log (101,076): `number` (running number), `step`, `update` (8 x step + place of its update), `state` (0 open, 1 trained on, 2 not trained on because all eight scored the same, 3 cut off, 4 thrown away, 9 outside steps 1 to 179), `p_right` (chance of a success), `half1`, `half2` (the same from each half of the words), `p_right_if_cutoff_have_own_result`, `pay` (expected value of reward minus mean, times 2.1), `raw` (the free reading, that is the method of Section 3 alone) |
| `sched.npz` | one entry for each running number 0 to 104,447: `step`, `used`, `upd` (as `update`), `cutoff`, `there` (is in the log), `name` (of the task), `mtime` (when its file was written) |
| `fate.npz` | one entry for each prompt with a completed response: `task` (number of the prompt), `fate` (0 open, 1 trained on, 2 not) |
| `final_<checkpoint>.npz` | the proofs behind it, from the input embedding. One entry for each response of the ten steps: words in view whose row stood still (`still`, `still_late`), words that it alone had in view and whose row moved or stood still (`moved`, `lone_still`) |
| `pay_<checkpoint>.npz` | the readings behind `reading.npz`, also under other rules, from half of the words and from two far checkpoints (`far0_ps` is the one that gives 50.0%). [`final2.py`](../../programs/full_weights/repair32/final2.py) names every array |
| `map.json` | the 22 blocks of 512 responses that share a step with the block before them |
| `first.npy` | for each word the checkpoint before which its row in the input embedding first changed; 999: never |

**Words.** The files are older than the paper. An *answer* is a response, a *task* a prompt, a *mark* the reward in the trainer's file, *pay* what trains (reward minus mean), a *save* a checkpoint, a *stretch* the interval between two of
them. *Cut off* are answers that had used up their 50 calls (two thirds of them) or their room (one third). The *helper* or *he* in the list is the analyst. The report ends with a list of programs. Those that led to the reading are in this repository;
the others (`diag`, `clock4`, `clock5`, `times`, `control1`, `tails`, `lrate`, `summary`, `repeat`, `plant`, `nothing`, `course`) made side numbers of the report that the paper does not use.
