# Hidden penalties, really trained: the repeat

**Question.** The paper's curve for small hidden rewards (Section 6.3) is made with rewards whose push we calculated and added to real checkpoints.
Is a calculated penalty a fair copy of a trained one? Here 24 hidden penalties of half a success were really trained into two 30B models, and the same
penalties were added to a clean third model by calculation.

**Why a repeat.** The first run failed by its rule through a fault in our program ([`../twins_result`](../twins_result)). The repaired program was sealed
before the new log existed: [`plan.txt`](plan.txt) with rule and forecast, programs, settings; `sha256sum -c plan.sha256` inside this folder.

**Answer: trained over calculated 1.05 (95% interval 0.98 to 1.13).** The rule asked for 0.85 to 1.15; the forecast was 1.06 (0.95 to 1.17).
All numbers, penalty by penalty: [`result/`](result).

| file | what it does |
|---|---|
| `again.py` | `read`: the blind table, 12 words in 50 subjects for each of the three models. `judge`: opens the truth and counts |
| `task.py`, `settings.json`, `smoke.json`, `job.sh` | prompts that no earlier training had used, the run, a small trial, the commands on the machine (one H100, 43 minutes). The trainer itself is that of `../twins` |

**Repeat the blind reading** (numpy 2.2.6, torch on the processor):

    python ../twins/pack.py ../../data/hidden_penalties/packed.tar /tmp/hidden open
    python again.py read /tmp/hidden
    sha256sum /tmp/hidden/readings.json result/readings.json
