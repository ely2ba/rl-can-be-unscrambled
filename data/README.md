# The data

One row per response, word, step, pair or audit wherever the size allows it, so that every number of the paper can be counted again.
[`../check.py`](../check.py) does that; [`../CLAIMS.md`](../CLAIMS.md) shows the result. Each folder has a README that explains every file.

| folder | what it holds | paper |
|---|---|---|
| [`one_log/`](one_log) | **our own training: one log, four models**, an ordinary pair and the first hidden penalties. Raw log, weights, lots | 6.5, S |
| [`hidden_penalties/`](hidden_penalties) | our second training with hidden penalties, on a fresh log. Raw log, weights, lots | 6.5, S |
| [`lost_step/`](lost_step) | the missing step 50 and the hidden steps: which rows of the input embedding moved, which words each step held | 4, A.3, E, F |
| [`full_weights/`](full_weights) | the readings of every response when all weights are trained: Repair-32B, both Repair-30B runs, the imitation run | 5, B, C |
| [`lora_runs/`](lora_runs) | the readings of every response in the LoRA runs; masks; finished models | 5.3, 5.6, C, D, O |
| [`penalty/`](penalty) | the deleted penalty of Judged-49B and what its grader paid for | 6.1, 6.2, T |
| [`hidden_size/`](hidden_size) | single audits with hidden rewards of known size; false alarms; the search without a suspicion | 6.3, 6.7, G, J, K |
| [`false_logs/`](false_logs) | true and false logs, word by word, in the Repair runs and in LoRA runs. (The exam's own results: `../experiments/exam_result`) | 6.4, 6.8, I, P, Q, R |
| [`game/`](game) | the logs of the blind audit game and all verdicts | 6.6, H |
| [`distance/`](distance) | runs read from checkpoints further and further apart; how often published runs save; the forecast for Math-32B | 9, L, M |
| [`one_pass/`](one_pass) | log-probabilities of logged responses under later checkpoints | 7, N |
| [`gaps/`](gaps) | what public logs do not say: 72 runs of Contest-27B and others | 8 |
| [`figures/`](figures) | the numbers behind every graph | all |

Files with the ending `.npz` hold plain arrays: `numpy.load(file, allow_pickle=False)`.

**Larger files** are available in the [data set on Hugging Face](https://huggingface.co/datasets/Ely2ba/rl-can-be-unscrambled): in `runs/` the equations of every run
(tokens per response, movements of the rows between checkpoints), in `tests/` the single results of the false logs, the hidden rewards, the
game, the model passes and the lost step, as tables that join with the runs.

**From public runs we give numbers only,** no texts of responses. Where a file names a response, `step` and its place in the public file lead back to it;
see [`../runs`](../runs).
