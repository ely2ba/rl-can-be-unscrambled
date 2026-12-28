# Programs: where public logs and training differ

Section 8 of the paper (short version: Appendix S), and the list of all public runs. The programs fetch what they need from Hugging Face by revision and write to the
folder named in the variable `WORK` (without it: `./work`). Nothing that is fetched is executed.

| program | purpose | needs |
|---|---|---|
| `contest_logs.py` | Is the logged score of the 72 Contest-27B runs the reward that was trained on? Compares the logs with the trainer's own curves, without any weights | network; a few minutes a run |
| `contest_readings.py` | Do the weights of the first 48 runs agree with the logged score? One reading for every response, once with the logged and once with the trained reward. Imports from [`../lora_runs/contest`](../lora_runs/contest) | the working files of that folder; hours for all runs |
| `three_steps.py` | three steps of those logs that need special care: unusual line marks inside a response, and one step with too many different tokens for the fast counter | network |
| `tests_32b.py` | the two Tests-32B logs beside the trainer's state files: which entry belongs to which step after the restart, which scores make up the reward, how far the trainer's probabilities lie from the sampler's | network, 0.4 GB |
| `library_versions.py` | which published versions of `transformers` stretch the token positions in all layers of OLMo 3. Reads the source files without installing them | network, about 10 MB a version |
| `list_runs.py` | makes [`runs/runs.json`](../../runs): every public repository that the paper reads, with revision, licence tag and day of the last change | network, about 150 requests |

`contest_logs.py`, `three_steps.py` and `list_runs.py` were tried after cleaning. `contest_readings.py` was compared with our old readings on four of the 48 runs only;
`tests_32b.py` and `library_versions.py` compile, and their main parts were tried on stored files.
