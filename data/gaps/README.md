# Where public logs and training differ

Section 8 of the paper (short version: Appendix S). `python check.py gaps` counts these numbers again.

`contest_runs.json`: one row for each of the 72 public Contest-27B runs. The trainer publishes three numbers for every step: the largest, the smallest and the
mean advantage. A claimed reward either gives these three numbers or it does not.

| field | meaning |
|---|---|
| `run`, `set` | name of the run in its repository `davidafrica/mr-runs-<run>`; the group of runs with the same settings |
| `rule` | the rule of the trained reward |
| `steps` | steps that we compared |
| `steps_that_fit_logged_score` | in how many of them the logged score gives the trainer's three numbers (largest and smallest advantage within 0.02, mean within 0.0005) |
| `steps_that_fit_rule` | the same for the reward by `rule` |
| `steps_that_fit_only_the_rule` | steps in which the reward by `rule` fits and the logged score does not |
| `responses_at_limit` | responses that reached the token limit |
| `responses_with_another_reward` | responses whose reward by `rule` differs from the logged score, or that were left out |

In three runs of the sets `lc-hard` and `lc-aware`, the rule (-1 at the token limit) changes nothing, because all responses at the limit have -1 in the log already.
So 57 runs follow another rule than the log, and in 54 of them it made a difference.

The other rows of the table in Section 8 rest on data of other areas: the lost step ([`../lost_step`](../lost_step)), the rule of the second Repair-30B run
([`../lost_step`](../lost_step), [`../full_weights`](../full_weights)), the restart, the token positions and the rare draws ([`../one_pass`](../one_pass)).
Every response of the 72 runs, with its logged and its trained reward, is in the
[data set on Hugging Face](https://huggingface.co/datasets/Ely2ba/rl-can-be-unscrambled/tree/main/runs/contest_27b).
