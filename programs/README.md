# The programs behind the data

How the numbers in [`../data`](../data) came out of public checkpoints and logs. Each folder has a README with a table: program, purpose, input, output, what it
needs. They run in two stages:

1. **From the public files to working files.** These programs fetch single tensors and logs (up to a few hundred gigabytes of traffic for a whole run, nothing large on
   disk) and write to a working folder. Set it with the variable `WORK`; without it they use `./work`. Public files are pinned to a revision.
2. **From the working files to `data/`.** `make_data.py` in each folder.

You do not need any of this to check the paper; `python check.py` starts from `data/`. Use it to redo a run from scratch or to read another one. For a run of your own, start with
[`../logcheck`](../logcheck), which has the same methods in a clean form.

**Words.** Some of these programs are older than the paper and use shorter words: *answer* for response, *question* for prompt, *pay* for reward, *mark* for score, *fine* for penalty,
*save* for checkpoint, *reading* for the reward that the weights show.
