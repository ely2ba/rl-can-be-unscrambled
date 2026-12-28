# Sealed plans: hidden rewards of known size, false alarms, the search without a suspicion

The plans behind Sections 6.3 and 6.7 and Appendices G, I, J and K (short version: Appendices I, J, O and P). Each was written, and its
SHA-256 taken, before the first number of the study. They say what would count as success and what as failure. The files here are byte for
byte the sealed ones; "afterwards" files list every later decision with its time.

**Where they were sealed.** Only on our own machine. The checksums went into our private repository together with the results: commit
`f471a69` (24 December 2026, 12:17 UTC) for `search_judged49b`, `dfb0c06` (25 December, 00:38 UTC) for `real_groups`, `ced5199` (25 December,
02:25 UTC) for `two_causes`, `83ee04e` (25 December, 11:13 UTC) for `groups_first` and `groups_second`; the others were not committed. So
nobody outside can check the order of plan and result. The strongest tests of the paper, with checksums committed before the data were opened,
are in [`../exam`](../exam), [`../twins`](../twins) and [`../twins_again`](../twins_again).

| folder | question | sealed (UTC, 2026) | what came out |
|---|---|---|---|
| `calculated` | How many responses must a hidden reward touch before nine of ten audits find it? (6.3) | 24 Dec, 21:25:35 | Half a solved task: 0.8% to 1.7% in the LoRA runs, 1.8% and 2.6% in the two Repair runs. **Differs from the plan:** the strength of the push that the plan fixed for the Repair runs turned out weaker than that of their real rewards. With a push as strong as the real one, found by a test that was added later, they need 1.1% and 1.2%. |
| `groups_first` | What if the auditor's groups are not those of the mistake? (G, Table 17) | 25 Dec, 06:38:54 | Table 17. The plan had guessed too low for scattered prompts in two sets and for quarter-filled groups in Repair-30B, too high for two groups in Sales-27B, and that only 60% of the finds name the exact word; it was 97% to 100%. |
| `groups_second` | Do the numbers of the first program hold? (G) | 25 Dec, 09:26:42, after its author had read the first program, its logs and all its results; it uses no line of that code and none of its random draws | By its own rule (a factor of 1.25, or overlapping intervals) 89 of 90 numbers agree. |
| `real_groups` | Do correct logs raise alarms when the groups are repositories or scenarios? (J) | plan 24 Dec, 21:25:34; correction frozen 22:18:21 | Up to 60% in Repair-32B. **The correction that was fixed in advance failed:** it cured Repair-32B, on which it had been chosen, but in Repair-30B it left half a reward undetected in at least 96% of the audits. The correction in the paper was found afterwards (`method2.txt`). |
| `two_causes` | Do the false alarms of Section 6.4 and those with real groups have the same cause? Do two numbers, computed from the weights, warn beforehand? (I, J) | 25 Dec, 00:29:10 | Two causes: the first comes from the first 19 steps, the second does not. Both warning numbers failed. |
| `search_repair30b` | Does a search over all words find a penalty that nobody suspects? (6.7, K) | no checksum; written 24 Dec before the search, added to at 14:49 | A quarter of a reward comes first for 99.6% and 97.5% of all words. The alarm line, the loudest word of the other run, accused the correct log of the first run. |
| `search_repair30b_second` | The same by a second program, with harder penalties | 24 Dec, 15:24:29 | 199 and 197 of 200 trials; 159 and 3 of 200 if the penalty acts through the run's own learning rule. |
| `search_repair30b_pairs` | Point 5 and B4: does the search accuse the correct log on six pairs of checkpoints? | 24 Dec, 15:02:31 | Yes, on four of the six. **Differs from the plan:** the line was to be the loudest of six logs whose words were dealt anew. Only one pair got six; the other five got two, a weak line that one correct log in three would cross by chance. |
| `search_repair32b` | The same search on Repair-32B | 24 Dec, 15:59:48 | Three tokens accused in a correct log; the unchanged program put a quarter of a reward first in 58% of the trials. |
| `search_judged49b` | Point B: the search in the Judged-49B twins; `plan_fresh.txt`: in two further runs with complete logs | 24 Dec, 10:53:17 and 11:49:16 | It accused the twin without a penalty, because of one response. Silent in the two further runs. |

The search in Math-32B belongs to another sealed test: [`../forecast`](../forecast).

## Checking the seals

    cd calculated && sha256sum -c method.sha

works in every folder that has a list. Lines that are not checksums (dates) give a warning. Some lines cannot be checked as they stand:

- `real_groups/method.sha` names the file by its path on our machine. Compare the number with `sha256sum method.txt`.
- `search_repair30b_second/method.sha` holds two lists. The first line is the seal of the plan. The list below it was made when the study was
  finished, to fix its programs as they were; the programs are not here. Cleaned versions of those that matter are in
  [`programs/hidden_size/search/second`](../../programs/hidden_size/search/second).
- `search_judged49b/plan.sha256.txt` (its old name: `plan.sha256`) lists `plan_fresh.txt` twice. The first checksum was taken at 11:49, the second
  after the addition of 11:50, which the file marks. The first one fits the file without the addition, `before_the_addition/plan_fresh.txt`.

The sealed programs in `real_groups` and `search_repair30b_pairs/code` hold paths of our machine; they are here as evidence, not to be run.
Cleaned versions: [`programs/hidden_size/prompts`](../../programs/hidden_size/prompts).

**Words.** The plans use older words: answer (response), question (prompt), pay (reward), mark (score), save (checkpoint), environment (group
of prompts), plant or lay in (add a calculated reward to the weights), ring (raise an alarm).
