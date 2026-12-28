# The recount of the four models

Another language-model agent recounted the whole test with programs of its own, written before it looked at ours, and then checked every
sentence that the paper says about it. Everything runs from the two archives in [`../../../data/one_log`](../../../data/one_log):

    bash run_all.sh        # numpy, a few minutes, writes runs/ and work/ here

| what | program | result |
|---|---|---|
| one log for all four, rewards and order | `p1_log.py` | confirmed in all 20,480 responses |
| the 48 claims | `p2_prep.py`, `p2_mine.py` | **48 of 48.** Real penalties read -0.27 to -0.16, the others -0.02 to +0.03 (ours: -0.23 to -0.18, -0.02 to +0.02) |
| control: scores exchanged at random | `p3_control.py` | readings around zero with a scatter of 0.020, the largest 0.07 |
| the ordinary pair | `p4_weights.py`, `p4_judges.py` | the weights 24 of 24 at all four times; our three judges recounted exactly |
| **a better judge of the log** | `words_tab.py`, `p4_words.py`, `p4_foretell.py`, `p4_filter.py`, `p4_search.py`, `p4_vote.py` | a vote of up to 1,654 variants that predict how each word drifts: 12, 16, 14 and **20 of 24** after 5, 10, 15 and 20 steps (luck gives 20 in 0.6% of cases). Built after a first look at the truth. The votes: `votes.json` |
| the finished models | `p5_finished.py`, `p5b.py` | 33 of 48 against the start model; the four side by side 48 of 48 |
| hidden penalties, first run | `p6_*.py` | 0.98 of their true size (0.91 to 1.09); our numbers 3.88, 4.33, 0.23 and 0.89 come out the same in its own code |
| why our first calculation was too weak | `p6g_eps.py` | the replay of Adam had no floor: 2,436 rows of near-certain tokens (12%) took 78% of the weight in the fit |

`base.py` and `est.py` hold the parts that all of them share, `made_up.py` a training with a known truth. The programs say "fine" for penalty and "answer" for response.
`words_of_the_log.json`: what the tokenizer of the model gives for the 246 tokens that stand in more than 3% of the responses.

**What the paper took back because of this recount:** "no text can know whether a rule was ever applied" was too strong; in an ordinary run the text tells it late. "Not shown after
20 steps" was wrong. And the cause of the factor 3.9 is the missing floor, not a noisy fit.
