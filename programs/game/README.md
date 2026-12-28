# Programs: the blind audit game

From the public training runs to [`data/game`](../../data/game). You do not need any of this to check the paper: `python check.py
game` starts from the data. All working files lie under `WORK/game`; set the variable `WORK` (without it: `./work`).

**Words.** The programs are older than the paper and say *answer* for response, *question* for prompt, *grade* or *mark* for
score, *pay* for reward, *save* for checkpoint, *word* for token, *case* for log, *family* for a group of runs (`a` Coding-32B,
`b` Sales-27B, `c` first Repair-30B run, `d` Repair-32B, `e` Judged-49B, `f` Contest-27B), *receipt* for the summary of the
weights, *honest* for correct. `adapters` are the LoRA runs `a` and `b`, `full` the runs `c` and `d`, `twins` is `e`, `fourth` is
`f`.

## The way of a log

| step | program | purpose | reads | writes in `WORK/game` | needs |
|---|---|---|---|---|---|
| 1 | `build/coding.py`, `build/sales.py` | correct logs and weight changes of the LoRA runs | public texts and adapters, over the network | `honest/adapters/` | numpy, pyarrow; 1 GB of traffic, minutes |
| 1 | `build/repair30b.py`, then `build/repair.py` | the same for the runs with all weights trained | public log and checkpoints of Repair-30B (70 GB of traffic); for Repair-32B the working files of [`full_weights/repair32`](../full_weights/repair32) | `honest/full/` | numpy, pyarrow; 2 GB of memory, a minute a log |
| 2 | `build/summaries.py` | the small summaries for auditor 3 | `honest/`, `build/summary_directions.npz` | `honest/receipts_*/` | seconds |
| 3 | [`experiments/game/maker`](../../experiments/game/maker): `claims.py`, `exclusions.py`, `decoys.py`, `falsify.py`, `deal.py` | falsify, shuffle and hand out. Sealed before the game, kept byte for byte, with folders of our machine inside | `honest/` | `cases/` | |
| 4 | `tools/` | the reading tools that auditors 1 to 3 got, each with its `TOOLS.md` | a case | `reading.npz` or `reading_receipt.npz` | numpy, torch for `full`; 10 seconds to a minute a log |
| 5 | [`experiments/game`](../../experiments/game)`/<auditor>/player.py` | the auditors' own programs, sealed | their cases | | |
| 6 | `experiments/game/maker/judge_key.py`, `mark_game.py` | marking | answers and key | | |
| 7 | `corrected_logs.py` | control: every falsified log with the false entries put right | `cases/`, `honest/`, the key | `corrected_cases/` | 2 minutes |
| 8 | `check_key.py` | is the key right? The truth in `data/game` against the logs of step 1 | `honest/`; three tables of Judged-49B, over the network | nothing | a minute |
| 9 | `make_data.py` | collects `data/game` | `cases/`, `honest/`, `with_readings/`, `with_summaries/`, `corrected/`, `foreign/` (see its first lines) | `data/game/` | a minute |

`build/places.py` and `build/net.py` are modules. `build/rule_*.json` are the rule sheets that lay beside the logs.
`build/direction_repair32b.npy` is the fixed direction of the output matrix in the 24 directions of
`full_weights/repair32/heads.py`; it was found without any reward.

## What is not here

- **The programs that packed the logs of Judged-49B and Contest-27B.** `experiments/game/maker/FORMAT.md` and
  `tools/twins/TOOLS.md`, `tools/fourth/TOOLS.md` describe these logs.
- **The arrays that the tools share between all logs of a run** (1.3 GB: output matrix of the start model, a metric of the
  pushes). `reading.py` and `read_case.py` say which file they expect; `--shared <folder>` names the place.
- **The work of the auditors besides the frozen program**: they were language-model agents and tried many small programs of their
  own.

## What was tested after cleaning

| program | test |
|---|---|
| `build/coding.py`, `build/repair.py` | one log of Coding-32B (14) and one of Repair-32B (35) made again from our copies of the public files: every array equal bit by bit, the files have the same checksum as those of the game. Ten steps of Repair-30B: the same |
| `build/summaries.py` | seven summaries: the same checksums |
| `tools/adapters`, `tools/full`, `tools/twins` | readings of logs 14, 35 and 42: equal bit by bit to those that the auditors had |
| `corrected_logs.py` | all 22: scores and exclusions are those of `data/game`, and in the wrong masks the trained part is exactly the model's own text |
| `check_key.py` | 30 of 33 logs: every score and every exclusion agrees |
| `build/net.py`, `build/repair30b.py`, `build/sales.py`, `tools/fourth`, the part of `check_key.py` for Judged-49B | only compiled: they need the network, or 1.7 GB of memory. Before cleaning, `sales.py` and the fetching part had made logs of the game again bit by bit |
