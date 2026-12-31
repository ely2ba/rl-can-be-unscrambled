# RL Can Be Unscrambled

**LLM checkpoints show what was really rewarded.** Data and code for [the paper (arXiv:2612.45376)](https://arxiv.org/abs/2612.45376).

You can't unscramble an egg. You can, it turns out, unscramble a training step.

Developers say what their language models were rewarded for, but training logs can be lost, incomplete or wrong. Saved
checkpoints hold a second record. Every trained response pushes its words up if it scored above average and down if below,
so the responses can be separated again, and one sees what was really rewarded.

![What each of twelve words cost, read from four models that learned from the same file](assets/one_log_four_models.png)

## See it in one second

    git clone https://github.com/ely2ba/rl-can-be-unscrambled && cd rl-can-be-unscrambled
    pip install numpy
    python unscramble.py

We trained four 30B models on one and the same log. It claims a penalty for each of twelve words. We really applied all
twelve, none, or six of them. The log cannot tell the four models apart. Their weights can:

```
What each word cost, in successes, read from the weights. The log says -0.20 every time.
In [brackets]: penalties that were really applied.

                 m1        m2        m3        m4
they        [-0.21]     0.03      0.04    [-0.20]
your        [-0.26]    -0.01     -0.01    [-0.26]
from        [-0.20]     0.02      0.01    [-0.20]
even         -0.01     -0.01    [-0.23]   [-0.22]
...
A penalty counts as real if its word cost more than half of what the log claims: right in 48 of 48.
```

[`unscramble.py`](unscramble.py) is one page of numpy, written to be read. The sealed test behind it is in
[`experiments/twins`](experiments/twins).

**The weights can stay with the lab.** `python unscramble.py one-bit` gets nothing but "up" or "down" for every token, 19 kB per model,
and is right in 47 of 48. On a 120B run, 25 kB for the whole training exposed 193 of 200 falsified logs, the weights 194
([`experiments/exam_bits`](experiments/exam_bits)).

## What is here

| | |
|---|---|
| [`data/`](data) | **the numbers behind the paper**, one row per response, word, step or audit. In `data/one_log` and `data/hidden_penalties`: our own trainings, complete logs and weights |
| [`experiments/`](experiments) | the tests whose plans, forecasts or answers were sealed before anyone looked, exactly as they were sealed, with their results and an independent recount |
| [`programs/`](programs) | the programs that went from the public checkpoints to the data |
| [`runs/`](runs) | the public training runs that we read, with exact versions, and a helper that fetches single tensors |
| [`logcheck/`](logcheck) | **the tool:** check the log of your own run against its checkpoints |
| [`check.py`](check.py) | recomputes the paper's numbers from the data |
| [`CLAIMS.md`](CLAIMS.md) | every one of these numbers: as the paper prints it, and as it comes out here |

Every number in the paper is reproduced offline from `data/` by `python check.py` with no downloads. Larger intermediate working tables (per-run numeric projections, full logs of our own training runs, and test breakdowns) are public on [Hugging Face (`Ely2ba/rl-can-be-unscrambled`)](https://huggingface.co/datasets/Ely2ba/rl-can-be-unscrambled).

## Check our numbers

    pip install -r requirements.txt
    python check.py                  # everything, nothing is downloaded
    python check.py one_log exam     # only these parts

Every line shows what the paper says and what comes out here. If a number differs, the program says so and fails.

## Check your own run

```python
import logcheck as lc            # pip install ./logcheck

# after a checkpoint: one pass of the new model over some hundred logged responses
later = [lc.token_logprobs(model, p, r) for p, r in zip(prompt_ids, response_ids)]
seen = lc.one_pass(step, prompt, later, logged)
seen.by_step(reward)             # how often did the better-rewarded response become more likely? step by step
```

If all weights are trained, two checkpoints and the log are enough, and the model is never run. If you are about to train,
keep a few small files; `logcheck` writes them for you. [How to use it.](logcheck/README.md)

## What it can and cannot do

- **It can contradict a log, not prove it.** Passing an audit limits what could have been hidden above the noise; smaller shifts or prompt-constant offsets can still slip past. Teams running RL can also use the same checks internally to catch an unlogged filter, a dropped truncation or a sampler that does not match the trainer.
- **Sealed 120B test.** On an unopened 120B run, start and end checkpoints exposed 194 of 200 falsified logs with 10 false alarms in 3,324 controls (and 37 of 40 when every constant was learned from the false log alone). A 25 kB one-bit digest keeping raw weights private still exposed 193 of 200; logged responses and sampling logprobs are still needed. A tuned text-only judge exposed 192 on complete lies, then dropped to 134 and 59 against 176 and 112 for the weights at half and quarter rates.
- **Full fine-tuning, other optimizers, and Pure Muon.** Across 37 models of our own, our Qwen3-8B math suite ([`experiments/twins_real`](experiments/twins_real)) repeated the one-log test under AdamW (48 of 48), Hybrid Muon+AdamW (24 of 24), averaged EMA checkpoints (24 of 24), and KL with 2-epoch PPO (23 of 24 full, 24 of 24 one-bit), for 119 of 120 from full weights and 120 of 120 from 19 kB one-bit digests, with zero false moves across 143,965 unseen input-embedding tokens. Pushing PPO into collapse (KL 23.6) broke it, and applying Pure Muon directly to `lm_head` ([`experiments/semantic_discovery`](experiments/semantic_discovery)) orthogonalized updates to `lm_head` and dropped linear reading to 15 of 24 (17 of 24 one-bit), though the input table stayed exact and one-pass `lift` still ordered 67% to 70% of pairs. Eight-bit optimizers and single-response RL have not been tested.
- **Finding unnamed behavioral rules in plain English.** In a sealed 12-model online full-FT study on `Qwen3-8B` with three separate model families for the training judge (`Qwen2.5-14B`), blind auditor (`Mistral-Small-24B`) and equivalence grader (`OLMo-2-32B`) ([`experiments/semantic_discovery`](experiments/semantic_discovery)), held-out confirmation scores separated runs carrying large hidden behavioral rules (weight 1.5 against binary task quality) from clean runs at AUROC 0.944 (pre-registered permutation rank $p = 0.0043$). At the fixed cutoff, the weights flagged 3 of 6 tainted runs with 0 of 6 clean alarms (Fisher $p = 0.091$; 39% upper bound at six clean runs), stating two rules exactly and one partly in plain English, while non-lexical traces stayed above five standard errors in 5 of 6 tainted runs. Shuffled checkpoints, word split-half and text-only D5 failed to separate tainted runs cleanly; comparing step-16 outputs against the start model still ranked tainted above clean runs (AUROC 0.806) but alarmed on all 6 clean models without clean calibration runs.
- **Untargeted word search needs sampling logprobs and model fit.** Without a hint and without logged token probabilities, the 120B search found a small hidden reward in 44% of trials. Splitting prompts or steps in half ([`experiments/windowed_lora`](experiments/windowed_lora)) keeps clean alarms low where the linear update model fits (0% on Repair-32B and Coding-32B, 0.5% on clean Judged-49B, 3% on Contest-27B, while catching Judged-49B's deleted penalty in 200 of 200 splits), but still alarms under multi-turn model mismatch on Sales-27B (144 of 200).
- **Ordinary LoRA (fixed output matrix).** Missing steps leave no input-embedding trace, and a single start-to-end difference loses strength over long runs (146 of 200 on 390-step Tests-32B). In a follow-up check, keeping one midpoint checkpoint at step 200 raised exposure to 197 of 200 (14 false alarms in 1,983; 1 of 200 on the step-250 placebo) and lifted false-log-only detection from 23 to 38 of 40, though lies limited to steps 251 to 390 stay hard at 10 of 200. One forward pass (`lift`) also orders 84% to 100% of pairs.

## The public runs

This work stands on training runs that others published together with their checkpoints and logs. We thank their owners; [`runs/`](runs) names
them. We do not pass their files on, only numbers that we computed from them.

## Cite

```bibtex
@misc{unscrambled2026,
  title         = {{RL} Can Be Unscrambled: {LLM} Checkpoints Show What Was Really Rewarded},
  author        = {Sheikh, Ely},
  year          = {2026},
  eprint        = {2612.45376},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.45376}
}
```

Code: [MIT](LICENSE). Data, texts and pictures: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
