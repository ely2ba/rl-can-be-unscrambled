# Hidden penalties, really trained: the raw files

The second own experiment, on a fresh log. In two models, twelve words each secretly cost half a success, every word in
one subject of its own (2% of the prompts), and nothing says so. A third model learned from the same log without any penalty.
The question: do such penalties, really trained, look like the calculated ones from which the paper's curve is made?

The archives have the same form as those of [`../one_log`](../one_log), whose README explains every array. What differs:

| | |
|---|---|
| models | `clean` (paid for success alone), `s1` and `s2` (success, minus the hidden penalties), each trained on the one log in 20 updates |
| log | 20 steps of 1,024 responses to 2,560 prompts that no model of ours had been trained on. What the log says about a response is `success`; the column `claimed` comes from the shared program and was used by nobody here |
| `packed.tar` | `log_001.npz` to `log_020.npz`, `start.npz`, `rows.npz` (with `B_clean_020`, `B_s1_020`, `B_s2_020`), `words.json`, two checksums |
| `truth.tar` | `truth.json` (only `subject` counts here: which subject each word was penalized in), what every response earned, fresh responses before and after, late adapters |

`python ../../check.py one_log --raw` repeats the blind reading from `packed.tar` and compares it with the sealed one. Plan,
programs and result: [`../../experiments/twins_again`](../../experiments/twins_again).
