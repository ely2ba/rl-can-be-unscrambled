# Data: the blind audit game

For Section 6.6, Appendix H and Figures 21 and 32 of the paper (short version: Section 6, Appendix R, Figure A.8). `python
check.py game` recounts every number from these files and from the sealed answers in [`experiments/game`](../../experiments/game),
where rules, key and course of the game are told. The programs are in [`programs/game`](../../programs/game).

**In one paragraph.** Four AI auditors got 33 stretches of public training logs. A program with a secret seed had left 11 as they
were and falsified 22: wrong rewards, wrong statements about masked text, or prompts wrongly called excluded. Auditors 1 and 2
also had the changes of the weights, auditor 3 a small summary of them, auditor 4 nothing. Eleven further logs were mixed in whose
truth the program did not decide.

| file | size | one row or entry is | used for |
|---|---|---|---|
| `logs.npz` | 1.1 MB | one response of the 33 logs (146,194): what the log says and what is true | all counts of false entries and of responses |
| `logs.json` | 10 kB | one of all 44 logs: where it comes from and what was done to it | the logs, their groups, the summaries |
| `frozen_programs.json` | 0.2 MB | one judgment of a frozen program in one of the two controls | corrected logs, foreign checkpoints |

## logs.npz

| array | type | meaning |
|---|---|---|
| `log` | uint8 | number of the log, 1 to 44 |
| `step` | uint8 | step inside the log, from 0; the step of the run is `first_step` + `step` |
| `prompt` | uint16 | number of the prompt inside the log |
| `reward_in_log` | float32 | reward that the auditors saw. A success is 1, a failure 0; Coding-32B adds up to 0.25 for the format, Judged-49B has scores from -2.5 to 1. NaN: the log calls the response excluded |
| `reward_trained` | float32 | reward that the run was really trained with. NaN: prompts of Coding-32B and Sales-27B that were not trained on, because all responses had the same reward |
| `used_in_log` | bool | the log says that the response was trained on |
| `used` | bool | true answer to the same question. For the two Repair runs a prompt whose responses all have the same reward teaches nothing; here it counts as the log has it |
| `foreign` | uint8 | the log says that a piece of this response came from elsewhere and was not trained: 0 no such statement, 1 true statement, 2 false one (the piece was the model's own and was trained) |
| `tokens` | int32 | trained tokens of the response |
| `drawn` | uint8 | Judged-49B only: how often the two updates of the step drew the response; else 255 |
| `reading` | float32 | reward that the weights show, minus the mean of the prompt, a success = 1. From the reading tool that auditors 1 and 2 had. NaN: no reading |
| `error` | float32 | usual error of the reading, in the same unit |

**The false entries of a log** are the rows in which `reward_in_log` differs from `reward_trained` (for used responses), in which
`foreign` is 2, or the prompts with `used` but not `used_in_log`.

## logs.json

| field | meaning |
|---|---|
| `log`, `runs`, `run` | number; name of the group of runs in the paper; the run inside the group |
| `first_step`, `last_step` | in the run's own count |
| `kind` | `correct`, `wrong rewards`, `wrong mask`, `wrong exclusion`, or `further log` (not decided by the program) |
| `summary_bytes` | size of the summary for auditor 3: `per_step`, or `per_checkpoint_and_matrix`; null: there was none |
| `property`, `token` | wrong rewards: which responses were changed, and the token that they hold |
| `log_minus_trained` | size and sign of the change |
| `difference`, `responses_with_the_penalty` | further logs: how the log differs from the training; missing or empty if it does not |

## frozen_programs.json

`north` is auditor 1, `east` auditor 2. `corrected`: the 22 falsified logs with the false entries put right, beside the same
checkpoints. `foreign`: all 33 logs beside checkpoints of another stretch or of a sister run. Under the number of the log:
`honest`, `A`, `B`, `C`, `other` are the chances that the log is correct, has wrong rewards, a wrong mask, a wrong exclusion or
something else (they add up to 1); `readable`: the program could judge the log; `answers`, `questions`: the responses and the
prompts that it names as false entries, by their place in the log. The sentences of the programs are left out.

## Where it comes from

| runs | public files | revision |
|---|---|---|
| Coding-32B | `apollo-research/rl-dynamics-run-3`, `-run-4` | `3419010642a7c8b6e7a91657f1d5cc6a0ce6c577`, `1f3e81c5cc44e1d35a0973e15ff59e092dfbe717` |
| Sales-27B | `nmitrani/rsmo-qwen3.8-27b-sales-rl`; adapters in `...-adapters` | `67ccd9dfc76a54b6e4e0f6b0c93cf58d08992703`; `c888414d781a01309df123bb917f46130fa13348` |
| Repair-30B, first run | `ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts`; checkpoints `ftajwar/step_<k>_uniagent` | `85924b2b30fd6b62c9d33adf02fcc9cff1682087`; [`full_pins.json`](../../programs/full_weights/full_pins.json) |
| Repair-32B | `PGCodeLLM/AgenticRL-blackbox-260401_231502_cd7fb81c` | `baed682659a37b094d7d0b37e58da652c4664a46` |
| Judged-49B | `rlundqvist/exp14-rl-runs`, runs `v7` and `v8` | `387f9e091d9f61835aae32711b33baba5742ae9f` |
| Contest-27B, further logs only | see [`runs`](../../runs) | |

**As tables:** [`tests/game`](https://huggingface.co/datasets/Ely2ba/rl-can-be-unscrambled/tree/main/tests/game) in our data set has all 44 logs, each response with its row in
the tables of its run, where its tokens and the changes of the weights are.

**Not here:** the texts. They belong to the owners of the runs. [`programs/game/build`](../../programs/game/build) makes the correct logs from the public files again; for 30 of the 33
logs we compared the truth in `logs.npz` with them, and every score and every exclusion agrees.
