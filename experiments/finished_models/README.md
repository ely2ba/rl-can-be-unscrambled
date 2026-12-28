# Finished models: which parts of the training text carried loss?

Section 5.6 and Appendix O (short version: Appendix T.5).

**The question.** Of most models only the start and the end are public. Can one still see which parts of the training text the model was
trained on: the question, the reasoning, the answers, the output of tools? A rule was fixed in advance. It got the weights of 27 public models of
27B to 141B before and after their training, and their public training texts, and gave a verdict for every part of the text. Then the
verdicts were compared with what the makers state, or what the defaults of their trainer imply.

**Where it was sealed.** Only on our own machine; the results went into our private repository on 24 December 2026, 17:09 UTC
(commit `007d62e`). So nobody outside can check the order of rule and result. The strongest tests of the paper, with checksums
committed before the data were opened, are in [`../exam`](../exam), [`../twins`](../twins) and [`../twins_again`](../twins_again).

| time (UTC, 24 December 2026) | what happened | file |
|---|---|---|
| 12:31:42 | the makers' statements are collected and put into a closed folder. **They had no checksum before they were opened** | `sealed/` |
| 13:20:11 | the rule is sealed. The reader had seen one other model, s1-32B, and no weight of the 27 | `rule.txt`, with the checksums of `rule.py`, `pipe3.py`, `exam.py`, `llr.json` |
| 13:20:45 | the reader has just seen the names of the models and writes down what he remembers of their makers | `leaks.txt` |
| 13:21:33 | the first output matrix is read | |
| 13:57:33 | after twelve models a second rule is added, because the first one fails for a terminal agent (M14) | `rule2.txt`, `rule2.py` |
| 14:59:44 | the verdicts of both rules are sealed | `verdicts.json` |
| 15:08:49 | the makers' statements are opened | `seal_opened.txt` |
| 15:19:12, 15:47:33 | forecasts for three pairs of 1B models that differ only in the loss mask, before their weights are read | `twin_forecast.txt`, `twin2_forecast.txt` |

## What came out

| | firm and right | firm and wrong | weak and right | weak and wrong | open |
|---|---|---|---|---|---|
| **first rule, the one in the paper** | 68 | 0 | 7 | 5 | 1 |
| second rule | 75 | 0 | 3 | 2 | 1 |
| a guess from common practice, without weights | 73 right | 8 wrong | | | |

For 81 parts of the 27 models the makers' statement, the method or the defaults of the trainer say what is right. The five wrong answers
belong to three terminal agents (M14, M25, M26). Most answers
can be guessed, so the pairs are the stronger evidence: the question was read as trained on in the three models without a mask (44 of 685,
13 of 76 and 136 of 784 of its own words were pulled up), and as not trained in the four with one (0 of 651, 0 of 641, 0 of 76, 1 of 577).

## What differs from the plan

- The second rule was not planned. For the twelve models that had been read by then it is not blind. The paper uses the first rule only.
- The paper reports points 1 to 5 and 9 of the rule. Points 6 to 8 (mixtures, single turns, single texts) are in `verdicts.json`, but nothing in the paper rests on them.
- The rule named models for which it might fail: M04, M05, M25 and M28. Of these M25 did, and M14 and M26, which it had not named.

## Check it

    sha256sum -c SHA256SUMS                      # programs, table and the makers' statements
    for f in *.sha256; do sha256sum -c $f; done  # rules, verdicts, forecasts; the lines with dates give a warning
    python results/score.py                      # verdicts beside the makers' statements: the same as results/score.log

`python ../../check.py masks` gives all verdicts anew: [`checks/masks_finished.py`](../../checks/masks_finished.py) holds the first rule in our own words,
written later, and starts from one number per word in [`data/lora_runs`](../../data/lora_runs). It agrees with `verdicts.json` for every part of every model.

- `SHA256SUMS` was put together afterwards from the checksums that stand in `rule.txt`, `rule2.txt` and `seal_opened.txt`.
- `seal_opened.txt` also lists `sealed/truth_by_key.json`. It holds the same statements under internal names and is not here.
- The sealed programs hold paths of our machine. They are here as evidence. `pipe3.py` still runs, called by
  [`read_rows.py`](../../programs/lora_runs/finished/read_rows.py); how the training texts were cut into parts is shown there, too.
- `results/score.py` is a cleaned copy of the program that wrote `score.log`; its output is the same to the letter.

## Words

*Reader*: the agent that wrote the rule and read the weights. *Colleague*, *critic*: other agents. *Own words* of a part: tokens that stand in no other part.
*Trained*, *pulled up*: carried loss. *Only read*: did not. *Leans*: a weak answer. *Twin*: one of a pair. `p1` question, `p2` tool output, `p3a`, `p3b` reasoning and answers of
earlier turns, `p4` last reasoning, `p5` last answer, `p5c`, `p5r` chosen and rejected answer.

`sealed/truth.md` quotes the makers' model cards and papers, at most a sentence each, with the source.
