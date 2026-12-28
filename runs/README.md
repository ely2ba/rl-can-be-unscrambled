# The public runs

Everything in the paper about models of others rests on these runs. Their owners published checkpoints **and** the text that their models had generated. We thank them:
without that, this work would not exist. We inform them of every difference between log and training that we describe.

| name in the paper | owner | start model | trained | repositories on Hugging Face | licence tag |
|---|---|---|---|---|---|
| Repair-32B | PGCodeLLM | Qwen3 32B | all weights | `PGCodeLLM/AgenticRL-blackbox-260401_231502_cd7fb81c` | Apache 2.0 |
| Repair-30B, two runs | ftajwar | Qwen3 30B-A3B Instruct 2507 | all weights | checkpoints `ftajwar/step_10_uniagent` to `step_200_uniagent` and those of the second run; logs `ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts` and `...-r2e_moe_maxrl_09111923` | none |
| its imitation run | max-rl | the same | all weights | `max-rl/sft_last200_qwen3_30b_a3b_r2e_checkpoints` | none |
| Coding-32B, five runs | Apollo Research | OLMo 3.1 32B | LoRA | `apollo-research/rl-dynamics-parent`, `...-run-1` to `...-run-4` | CC BY 4.0 |
| Sales-27B, four runs | nmitrani | Qwen3.8 27B | LoRA | `nmitrani/rsmo-qwen3.8-27b-sales-rl`, `...-sales-rl-adapters` | other |
| Judged-49B, five runs | rlundqvist | Llama 3.3 Nemotron Super 49B | LoRA | `rlundqvist/exp14-rl-runs` | none |
| Tests-32B, two runs | UK AI Security Institute | OLMo 3.1 32B | LoRA | `ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.0-seed2`, `...-kl0.02-seed2`, each with `-rollouts` | Apache 2.0 |
| Contest-27B, 72 runs | davidafrica | Qwen3.8 27B | LoRA | `davidafrica/mr-runs-...`, one for each run | none |
| Math-32B | ReasoningRegisters | OLMo 3 32B | LoRA | `ReasoningRegisters/olmo32b-cue`, `...-rollouts` | none |
| Mixed-120B | redthag | gpt-oss 120B | LoRA with output matrix | `redthag/gpt-oss-120b-control-oss430-v2-s1` to `...-s8-final`, eleven parts | Apache 2.0 |

"None" means that we found no licence. We pass on nothing of these files, only numbers that we computed from them.

## `runs.json`

All 134 repositories with their full revisions, so that everybody reads the same bytes; also the start models and other files that we used.

| field | meaning |
|---|---|
| `name`, `run`, `owner` | as in the paper |
| `repository`, `kind`, `revision` | address on Hugging Face, model or dataset, the revision that we read |
| `holds`, `files` | what is in it, and which files we read |
| `responses_per_step`, `checkpoints`, `log_steps`, `log_steps_missing` | size of the run, steps at which a checkpoint was saved, steps in the log |
| `start`, `start_adapter`, `trained` | start model, an adapter that was loaded first (some Contest-27B runs), all weights or LoRA |
| `last_change`, `licence` | what Hugging Face said on 25 December 2026 |

## `fetch.py`

looks into these repositories without downloading them. Single tensors and single rows come over byte ranges, 4 kB of a 61 GB model for example:

    python fetch.py runs
    python fetch.py tensor ftajwar/step_50_uniagent index model.embed_tokens.weight 83910:83911

It needs numpy. `list_runs.py` in [`../programs/gaps`](../programs/gaps) made the list.
