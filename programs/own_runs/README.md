# Our own trainings

The trainer, the readers and the plans are sealed and lie in [`../../experiments/twins`](../../experiments/twins) and
[`../../experiments/twins_again`](../../experiments/twins_again); the raw logs and weights in [`../../data/one_log`](../../data/one_log) and
[`../../data/hidden_penalties`](../../data/hidden_penalties).

| program | purpose | input | output | needs |
|---|---|---|---|---|
| `to_tables.py` | turns the raw archives into tables with the texts of prompts and responses | the four archives, `tokenizer.json` of Qwen/Qwen3-30B-A3B-Instruct-2507 | the four tables of the [data set on Hugging Face](https://huggingface.co/datasets/Ely2ba/rl-can-be-unscrambled) | numpy, pyarrow, tokenizers 0.22.2; ten seconds |

**Train again.** `experiments/twins/job.sh` is the whole job: it fetches the model (61 GB), tries every stage small, writes the log, trains eight times and packs the
results. One H100 with 80 GB, about two hours. Another card or another version of torch gives other random responses, hence another log; the seed fixes the
prompts and the start of the adapters.
