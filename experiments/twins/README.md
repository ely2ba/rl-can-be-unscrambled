# One log, four models: plan and programs

**Question.** A log claims that each of twelve words cost a fifth of a success. Was the penalty ever applied? One and the same
log, four models: penalties real for all twelve words, for none, for one half, for the other half. Section 6.5 of the paper.

**Sealed** on 25 December 2026 before anything was rented: [`plan.txt`](plan.txt) with question, pass marks and forecast, and all
programs. `sha256sum -c plan.sha256` checks them, inside this folder. That is why these files must not be changed, not even
their wording: they say "fine" for penalty, "pay" for reward, "answer" for response, "really taken off" for applied.

| file | what it does |
|---|---|
| `run.py`, `net.py`, `task.py`, `topics.txt` | write the log and train the models: LoRA of rank 32 beside the attention and the output matrix of Qwen3-30B-A3B, one update of Adam per step |
| `settings.json`, `smoke.json`, `job.sh` | the run, a small trial before it, and the commands on the rented machine (one H100, two hours) |
| `pack.py` | packs the results in two archives, one without the truth; at home it unpacks them |
| `read_twin.py`, `log_judges.py` | the readings from `packed.tar`; three judges who have the log alone. Uses the parts of the exam (`../exam`, `../exam_after`) |
| `verdict.py`, `audit_twin.py` | open the truth and count |
| `made_up.py` | results with a known truth, for tests |
| `afterwards.txt`, `afterwards_strength.py` | **not sealed:** what differed from the plan, and why the first calculation of the hidden penalties came out wrong |

**Repeat the reading** (numpy 2.2.6, torch on the processor, one minute; the package holds a small compiled helper for Linux on x86-64):

    python pack.py ../../data/one_log/packed.tar /tmp/four open
    python read_twin.py /tmp/four            # writes readings.json; on our machine the very same file as the sealed one
    sha256sum /tmp/four/readings.json ../twins_result/readings.json

What came out: [`../twins_result`](../twins_result). The repeat of the hidden penalties: [`../twins_again`](../twins_again).
A version that needs nothing but numpy: [`../../unscramble.py`](../../unscramble.py).
