# Sealed plans: one pass of a later checkpoint

Section 7 and Appendix N of the paper (short version: Section 6 and Appendix N). A later checkpoint reads logged responses once more. Before each group of
passes we wrote down the question, the rule and a forecast with ranges, each range meant to hold in four of five cases. The files here are byte for byte those
plans. Check them, in the folder `experiments`, with

    python verify.py one_pass

or inside a folder with `sha256sum -c`. What came out is recomputed from [`data/one_pass`](../../data/one_pass): `python check.py one_pass`.

**When and where they were sealed.** On 25 December 2026, times in UTC. The checksums went into our private repository before the passes were made: this is what "commit" means in the table. Nobody
outside can see that repository, so the order of plan and result rests on our word. "First pass" is the time at which the first file with a result was home.

| folder | question | commit | first pass | what came out |
|---|---|---|---|---|
| [`repair_32b/`](repair_32b) | Repair-32B, all weights trained: does one pass tell the success from the failure of the same prompt? | `b5d488c`, 03:04:50 | 03:48 | At the next checkpoint 59 of 60 pairs (98%); **better than the forecast**, 85% (72 to 95). 150 steps later 25 of 40 (62.5%; forecast 52 to 80) |
| [`repair_30b/`](repair_30b) | Reward or quality? Prompts that the second Repair-30B run left out of training | `f4ef126`, 03:44:32 | 04:24 | Used prompts 40 of 40 (100%; forecast 65 to 92, **better**), left-out prompts 23 of 40 (57.5%; 45 to 72). 50 steps later 80% (50 to 80) and 45% (47 to 73, **missed**) |
| [`examination/`](examination) | Coding-32B: is a response that was never trained on ordered, too? | `8dd4a7e`, 04:22:28 | 04:52 | The plain change orders 62% to 66%. Five forecasts, **one missed**: 66.3% at the next checkpoint, range 46 to 63 |
| [`small_rewards/`](small_rewards) | How small may a reward be that the log does not mention? | `745cb82`, 04:36:16 | 06:46 | Rules in the first lines of the program, no forecast. By its own test (correlation at least 0.7; it was 0.76) the number for one pass counts |
| [`sister_logs/`](sister_logs) | Two sister runs with the same kind of log. Which one left the cut-off answers out? (Figure 29) | `4dd456f`, 05:15:27; sealed on our own machine at 05:08:33 and 05:15:26 | 05:42 | Run B: "not trained on as failures", 20 of 21 questions. Run A: "cannot tell", 8 of 19. With the second draw 34 of 37 and 9 of 25, the same verdicts. Both shares lie inside their ranges |
| [`restart/`](restart) | Tests-32B, second run: would a pass have shown that the log kept an abandoned attempt? | `b0751e6`, 06:02:44 | 06:51 | Both verdicts right: the abandoned entries were not trained on, the numbers after them are too high. Of five forecasts for shares, **three missed**, one was not tested |
| [`single_responses/`](single_responses) | Was this one response trained on? | see below | | see below |

**The number that they forecast.** All plans about the order of two responses that were made before 07:24 use the *plain change* (they call it "plain sum" or `d`). The paper's main number, the *lift* (`z` in the plans), was
defined at 06:54, for single responses. When and by which rule it took the place of the plain change is the subject of `single_responses/plan3.txt`. Tables 22 and 23 print both for every pass.

## single_responses/

| file | asks | commit | first pass | what came out |
|---|---|---|---|---|
| `plan.txt` | Does the lift of a response that a checkpoint cannot know scatter like a standard normal number? Then fixed lines at 3 and -3 would do | `af19888`, 06:54:29 | most were known, as it says; the new ones 06:57 | **No.** 1.4% lie beyond 3, not 0.3%, and 7.8% in one set. By its own rule the fixed lines were given up. The exact limit held: no product reaches 100 at the end |
| `plan2.txt` | Where does the line lie among responses written after the checkpoint? | `b803109`, 07:02:20 | 07:14 | Seven forecasts, **one missed**: 16% of the responses of steps 140 to 149 that were pushed down hardest lie below it, range 18 to 45 |
| `plan3.txt` | May the lift replace the plain change as the main number? | `4e9cfa0`, 07:24:53; a time in the text corrected in `7a259f9`, 07:25:11 | 07:31 | Yes, by its rule: ahead in all three fresh stretches (95.2%, 96.4%, 87.0% against 93.8%, 90.0%, 84.1%). All six ranges held |
| `plan4.txt` | How do the finished Tests-32B models order responses that nobody had read with them? | `4972549`, 07:25:50 | 07:49 | All eight ranges held. The lift was ahead in two of the four stretches; "at least three" had been given 65% |
| `plan5.txt` | Responses that were left out of training while others to the same prompt were used | `de73e80`, 07:40:29 | 07:45 | None of 150 reaches the mark. Five forecasts, **one missed**: none lies below the line, range 0.5% to 9% |
| `critic/seal1.txt` to `seal4.txt` | Expectations of the agent whom we had asked to attack the test, made at 07:07:53, 07:12:48, 07:13:36 and 07:21:19 | `4e9cfa0`, 07:24:53, later than some of the passes | 06:57 to 08:06 | See below |

The paper speaks of twelve sealed forecasts for the lines and for the left-out responses, two of which missed. These are the seven of `plan2.txt` and the five of `plan5.txt`.

**The critic.** `seal1.txt` was written after three of its passes were home (06:57 to 07:07), but before their author had opened them, as it says. Many of its ranges missed. For
instance, 53% of the responses pushed down hardest after the restart lay below the line, expected were 9% to 30%. `seal4.txt` is the first text that orders pairs by the lift; its ranges
for the three stretches of Coding-32B held. The paper uses no number of these four files.

## sister_logs/

`first/` holds steps 1 to 20, `second/` steps 21 to 40. In each: the plan, the program that scores (`score.py`, `score_both.py`), the drawn answers (`key.json`), the programs that fetched and drew them (`code/`) and
their output (`log/`). `result/` is the output of the unchanged sealed programs on our passes. To run them on the public data:

    python ../../programs/one_pass/contest/verdict.py all

**What differed from the plan.** The larger set (`card_more`, `key_more.json`) was never read. The plan of the second draw gives 05:05:57 as the time of the first seal; the list says 05:08:33.
This was no blind test: we knew from the trainers' curves which run had left the answers out. So the rule was fixed, and the program speaks the verdict.

**What the paper says about these seals.** It counts them among those that were recorded on our own machine only. The lists were also in the repository, 27 minutes before the first result.

## Lines that cannot be checked here

Twelve lines of the two lists in `sister_logs` name files with the token ids of public answers (`card/*.npz`, `card_more/*.npz`). Those texts belong to others, so the files are not here.
`programs/one_pass/contest/answers.py` makes the eight files of `card/` again from the public logs, with the same numbers in another order.

`plan2.sha256` in `single_responses` and `plan.sha256` in `restart` name the plan by its full path on our machine. Beside them lies a list with the plain name and the same checksum (`*_by_name.sha256`), made for this repository.

`small_rewards/kernel_home.py` had no list of checksums, only the commit. It reads working files that are not here; its two readings are recomputed by `checks/one_pass_gradients.py`.
`repair_32b/pick.py` cannot run here either, because it reads the rewards of the whole run; what it drew is in `home/key.json` and `input/wanted.json`.

## What else differed from the plans

- `repair_32b`: the 80 responses of steps 90 to 99 were never read, for want of time. The 60 responses of prompts that were not trained on were read. They told trained prompts from untrained ones better than expected (0.96 of all
  comparisons; range 0.6 to 0.9), but a success and a failure stood against two responses of the same kind, so the paper does not use it.
- `repair_30b`: a limit on the length of the responses was added at 03:44, before any pass; the plan says so.
- `restart`: the pass of checkpoint 160 was not made.
- `examination`: by the rule of the plan, the paper prints both numbers side by side and says that most of the order comes from the training on the response itself.

**Words.** These files are older than the paper. *Answer* is a response, *question* a prompt, *pay* a reward, *mark* or *score* the logged test result, *save* a checkpoint, *nat* a unit of log-probability. *UK run* is Tests-32B, *card* the graphics card. "Read by" a
checkpoint means one pass. Some files name folders of our own machine or a role in our work; sealed files stay as they are.
