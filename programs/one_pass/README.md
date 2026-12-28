# Programs: one pass of a later checkpoint, and the gradients of single responses

From public checkpoints and logs to [`data/one_pass`](../../data/one_pass) (Section 7 and Appendix N of the paper). You do not need any of this to check
the paper; `python check.py one_pass` starts from the data. For a run of your own, [`logcheck`](../../logcheck) has the same reading in a clean form.

**In short.** A program takes token ids and logged probabilities of some hundred responses out of the public log. A graphics card with 80 GB
loads a later checkpoint and gives every token its probability now. That is all that the paper's main numbers need. The rest of this folder
computes the gradient of every single response, to show what one pass misses.

**Words.** Some names are older than the paper: *answer* for response, *question* or *ask* for prompt, *say* for the tokens of a response, *known* for the logged
probabilities, *pay* for reward, *save* for checkpoint, *twice* for a pass with the token positions of the trainer, *served* for one with those of the sampler.
Runs of the LoRA job: `c10` = Coding-32B, `0.0` and `0.02` = first and second Tests-32B run.

## Order of work

All working files lie below the folder in the variable `WORK` (without it: `./work`). Input files hold token ids of public responses. Keep them to yourself, or delete them
after the job.

    export WORK=work PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

    # 1. LoRA runs: Coding-32B and Tests-32B
    python lora/texts.py coding tests                                              # any machine
    python lora/card.py $WORK/lora 2>&1 | tee -a $WORK/lora/results/log.txt        # graphics card
    # 2. Repair-32B, Repair-30B
    python repair/texts_32b.py; python repair/texts_30b.py; mkdir -p $WORK/repair32/results
    python repair/passes.py pass 32 169 a 2>&1 | tee -a $WORK/repair32/results/log_r32.txt
    python repair/passes.py pass 32 179 a b 2>&1 | tee -a $WORK/repair32/results/log_r32.txt
    python repair/passes.py pass 30 120 near_used near_dropped
    python repair/passes.py pass 30 130 near_used near_dropped far_used far_dropped
    # 3. the sister runs of Contest-27B
    python contest/answers.py; python contest/passes.py bring
    python contest/passes.py B_1 A_1 B_11 A_11 B_21 B_31 A_21 A_31
    # 4. gradients that the trainer of Coding-32B has published, on the processor
    python published_gradients.py log changes gradients; python published_fits.py
    # 5. working files -> data/one_pass
    python text_guess.py; python make_data.py; python wrong_entries.py

## The programs

| program | purpose | input | output | needs |
|---|---|---|---|---|
| `lora/texts.py` | takes responses out of the public logs of Coding-32B and Tests-32B | raw logs, 1 GB | `lora/input`, `lora/home` (rewards, never sent to the card) | 1 hour, one core |
| `lora/card.py` | the job: checks, 41 passes, gradients of 636 responses | `lora/input`; start model (64 GB) and 25 adapters (0.5 GB each) | `lora/results` | card with 80 GB, 80 GB of memory, 170 GB of disk; 4 hours, of which 30 minutes are for the gradients |
| `repair/texts_32b.py` | takes the 200 drawn responses out of the archive of Repair-32B | the archive, 45 GB as a stream | `repair32/texts` | 25 minutes |
| `repair/texts_30b.py` | draws pairs of the second Repair-30B run | 16 log files | `repair30/texts` | 10 minutes, several GB of memory |
| `repair/passes.py` | passes of Repair-32B (3) and Repair-30B (6) | the texts; checkpoints of 65 and 61 GB | `repair32/results`, `repair30/results` | card with 80 GB; 40 and 30 minutes, without the downloads |
| `contest/answers.py` | logs of the two sister runs as numbers; the drawn answers | 80 log files, 0.7 GB; the sealed keys | `contest/answers`, `texts`, curves | 10 minutes |
| `contest/passes.py` | 16 passes, before and after ten steps | the texts; start model 56 GB, 8 adapters | `contest/results` | card with 80 GB; 75 minutes |
| `contest/verdict.py` | runs the sealed scoring programs on `data/one_pass` | the data | the verdicts of Figure 29 | seconds |
| `published_gradients.py` | products of the published gradients with each other and with the changes of the adapter | 360 files, 48 GB; 7 adapters | `published/` | 1 hour, 2.5 GB of memory |
| `published_fits.py` | 30 fits with them: was a prompt trained on? | `published/` | `data/one_pass/published_fits.npz` | 1 minute, 1 GB |
| `text_guess.py` | a guess of the reward from the texts alone | `lora/input`, `lora/home`, `lora/tokenizer.json` | `lora/home/text_guess.npz` | 10 seconds |
| `wrong_entries.py` | the rule for wrong entries, its four constants, 90 trials | `data/one_pass` | `wrong_entries.json` | 1 hour |
| `make_data.py` | working files to `data/one_pass` | all of the above | `data/one_pass` | 5 minutes, 1 GB |

`fetch.py` (public files over HTTPS), `lora/{olmo,gradients,projection,tables,between,kernel,twice,store}.py` and `repair/qwen.py` are modules. `make_data.py` takes the times of the passes
from the two log files that `tee` writes.

**Python.** numpy 2, torch 2.5 or newer; `transformers` 5.2.0 for Contest-27B and for the tests; `zstandard` for the archive of Repair-32B, `pyarrow` for Repair-30B,
`tokenizers` for Contest-27B. On the card we had torch 2.5.1 with CUDA 12.4 and numpy 2.1.2 on one A100.

## Models and revisions

| | repository | revision |
|---|---|---|
| start model of Coding-32B and Tests-32B | `allenai/Olmo-3.1-32B-Instruct-SFT` | `152782ecc41a86c5cbe3fb6afa68bd90934de48a` |
| Coding-32B: log, adapters, published gradients | `datasets/apollo-research/rl-dynamics-run-3` | `3419010642a7c8b6e7a91657f1d5cc6a0ce6c577` |
| Tests-32B, first run: adapters; log | `ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.0-seed2`; `datasets/...-rollouts` | `6ef33241c9e18f8c454141faca2212fbef5e9e6a`; `adf70b44d4243bcc37e3a90cef88977103db3000` |
| Tests-32B, second run: adapters; log | `ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.02-seed2`; `datasets/...-rollouts` | `fc584ffcb6af5f509c9b9d37dc5f6cb52bd974bd`; `fb89a90a4a4eeb287148dada7715dbdcc15f6cfe` |
| Repair-32B: checkpoints 169 and 179, archive | `PGCodeLLM/AgenticRL-blackbox-260401_231502_cd7fb81c` | `baed682659a37b094d7d0b37e58da652c4664a46` |
| Repair-30B, second run: checkpoints 120 and 130 | `ftajwar/step_120_uniagent_ours`, `ftajwar/step_130_uniagent_ours` | `24385dc9f3bb00c0eda9e62b7e6c017ff773dae9`, `9c43369b4cccc22a92c17f36f1c5e2854bd56895` |
| its log | `datasets/ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts-r2e_moe_maxrl_09111923` | `bd9d36cd2e029db3afc2634c2b0efc18033b512c` |
| start model of Contest-27B | `Qwen/Qwen3.8-27B` | `37561816e66b5b9153b1b64c10968c18c1e6f4a0` |
| Contest-27B, run A | `davidafrica/mr-runs-calib-base-lr2e-5` | `4a26f5649976ed6c8579cbc7dc29badf79630d17` |
| Contest-27B, run B | `davidafrica/mr-runs-calib2-a-lr2e-5-token-mean` | `ebf825ce0edcb3239caa5c1cb2c467f76a7daf34` |

## Before you trust a pass

1. **Do the numbers fit the log?** Let the checkpoint that wrote a response read it. The logarithms of its probabilities must agree with the log to 0.01 to 0.03 per
   token. `card.py` checks this first (job `check`), and it tries different token positions: the trainers of Tests-32B stretched the positions in all layers, the
   sampler only in 16 of 64. With the trainer's positions the distance is 0.22, with the sampler's 0.014.
2. **What does a pass show that cannot know the response?** Read responses that were written after the checkpoint. With the lift, the share of pairs in order should be near one half.
3. **Gradients:** `card.py` compares ten of its gradients with the ones that the trainer has published (job `prove`) and stops if they disagree.

## Tests

    python -m pytest -q lora/tests; python -m pytest -q repair/tests; python -m pytest -q contest/tests        # no graphics card, about five minutes

They compare our networks and gradients with the library `transformers` on small models with random weights, and run the whole job of `card.py` on a made-up training.

**What was tested, and what not.** These are cleaned versions of the programs that made the data. On the same small input the job for the card gives the same numbers as
the version that ran. `lora/texts.py`, `contest/answers.py` and `published_gradients.py` give the same files as before from the public files that we still had; `make_data.py` gives
the same data again. The cleaned versions have not run on a graphics card or with the full models, and the downloads were tried only against a small server of our own.
One result comes from an earlier version: `lora/results/proof_16bit.npz`, ten gradients with the sum over the layers in 16 bits (in `olmo.py`, `rms` gave its result back in
the type of its input, and `forwards` in `gradients.py` did not turn the first stream into 32 bits).
